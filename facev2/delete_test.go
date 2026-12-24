package facev2

import (
	"context"
	"errors"
	"fmt"
	"reflect"
	"testing"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/rekognition"
	"github.com/aws/aws-sdk-go-v2/service/rekognition/types"
)

// testFaceId returns a valid, distinct AWS-format face ID.
func testFaceId(i int) string { return fmt.Sprintf("%08x-0000-4000-8000-%012x", i, i) }

// recordingCall is a fake DeleteFaces call: it records every request and
// answers each with respond (default: everything deleted).
type recordingCall struct {
	requests [][]string
	respond  func(n int, ids []string) (*rekognition.DeleteFacesOutput, error)
}

func (c *recordingCall) call(_ context.Context, in *rekognition.DeleteFacesInput) (*rekognition.DeleteFacesOutput, error) {
	ids := append([]string(nil), in.FaceIds...)
	c.requests = append(c.requests, ids)
	if c.respond != nil {
		return c.respond(len(c.requests), ids)
	}
	return &rekognition.DeleteFacesOutput{DeletedFaces: ids}, nil
}

func TestDeleteFaces_EmptyListMakesNoCall(t *testing.T) {
	c := &recordingCall{}
	got, err := deleteFaces(context.Background(), "col", nil, c.call)
	if err != nil {
		t.Fatalf("err = %v", err)
	}
	if len(c.requests) != 0 {
		t.Errorf("made %d AWS calls, want 0", len(c.requests))
	}
	if got.Deleted == nil || got.NotFound == nil || got.Failed == nil {
		t.Errorf("result lists must be non-nil: %+v", got)
	}
}

func TestDeleteFaces_RejectsBadInputBeforeCallingAWS(t *testing.T) {
	cases := map[string]struct {
		collectionId string
		faceIds      []string
	}{
		"empty collection":   {"", []string{testFaceId(1)}},
		"blank collection":   {"  ", []string{testFaceId(1)}},
		"empty face id":      {"col", []string{testFaceId(1), ""}},
		"not a face id":      {"col", []string{"photo-123.jpg"}},
		"upper-case face id": {"col", []string{"ABCDEF01-0000-4000-8000-000000000001"}},
	}
	for name, tc := range cases {
		t.Run(name, func(t *testing.T) {
			c := &recordingCall{}
			_, err := deleteFaces(context.Background(), tc.collectionId, tc.faceIds, c.call)
			if !errors.Is(err, ErrInvalidArgument) {
				t.Errorf("err = %v, want ErrInvalidArgument", err)
			}
			if len(c.requests) != 0 {
				t.Errorf("made %d AWS calls, want 0", len(c.requests))
			}
		})
	}
}

func TestDeleteFaces_DeduplicatesIds(t *testing.T) {
	c := &recordingCall{}
	a, b := testFaceId(1), testFaceId(2)
	got, err := deleteFaces(context.Background(), "col", []string{a, b, a}, c.call)
	if err != nil {
		t.Fatalf("err = %v", err)
	}
	if want := [][]string{{a, b}}; !reflect.DeepEqual(c.requests, want) {
		t.Errorf("requests = %v, want %v", c.requests, want)
	}
	if want := []string{a, b}; !reflect.DeepEqual(got.Deleted, want) {
		t.Errorf("Deleted = %v, want %v", got.Deleted, want)
	}
}

func TestDeleteFaces_SortsEveryFaceIntoOneList(t *testing.T) {
	deleted, gone, owned, silent := testFaceId(1), testFaceId(2), testFaceId(3), testFaceId(4)
	c := &recordingCall{respond: func(int, []string) (*rekognition.DeleteFacesOutput, error) {
		return &rekognition.DeleteFacesOutput{
			DeletedFaces: []string{deleted},
			UnsuccessfulFaceDeletions: []types.UnsuccessfulFaceDeletion{
				{FaceId: aws.String(gone), Reasons: []types.UnsuccessfulFaceDeletionReason{types.UnsuccessfulFaceDeletionReasonFaceNotFound}},
				{FaceId: aws.String(owned), Reasons: []types.UnsuccessfulFaceDeletionReason{types.UnsuccessfulFaceDeletionReasonAssociatedToAnExistingUser}, UserId: aws.String("user-7")},
			},
		}, nil
	}}
	got, err := deleteFaces(context.Background(), "col", []string{deleted, gone, owned, silent}, c.call)
	if err != nil {
		t.Fatalf("err = %v", err)
	}
	// silent: what real AWS does for a face that isn't in the collection.
	want := DeleteFacesResult{
		Deleted:  []string{deleted},
		NotFound: []string{gone, silent},
		Failed: []FaceDeletionFailure{
			{FaceId: owned, Reasons: []string{DeleteReasonAssociatedToUser}, UserId: "user-7"},
		},
	}
	if !reflect.DeepEqual(got, want) {
		t.Errorf("result = %+v\nwant     %+v", got, want)
	}
}

func TestDeleteFaces_SplitsLongListsIntoRequests(t *testing.T) {
	n := MaxDeleteFacesPerRequest + 10
	ids := make([]string, n)
	for i := range ids {
		ids[i] = testFaceId(i)
	}
	c := &recordingCall{}
	got, err := deleteFaces(context.Background(), "col", ids, c.call)
	if err != nil {
		t.Fatalf("err = %v", err)
	}
	if len(c.requests) != 2 || len(c.requests[0]) != MaxDeleteFacesPerRequest || len(c.requests[1]) != 10 {
		t.Errorf("request sizes = %d requests, want [%d 10]", len(c.requests), MaxDeleteFacesPerRequest)
	}
	if len(got.Deleted) != n {
		t.Errorf("Deleted %d faces, want %d", len(got.Deleted), n)
	}
}

func TestDeleteFaces_MissingCollectionFailsFastWithSentinel(t *testing.T) {
	c := &recordingCall{respond: func(int, []string) (*rekognition.DeleteFacesOutput, error) {
		return nil, &types.ResourceNotFoundException{Message: aws.String("collection col not found")}
	}}
	_, err := deleteFaces(context.Background(), "col", []string{testFaceId(1)}, c.call)
	if !errors.Is(err, ErrCollectionNotFound) {
		t.Errorf("err = %v, want ErrCollectionNotFound", err)
	}
	var awsErr *types.ResourceNotFoundException
	if !errors.As(err, &awsErr) {
		t.Errorf("the AWS error should stay reachable with errors.As: %v", err)
	}
	if len(c.requests) != 1 {
		t.Errorf("made %d AWS calls, want 1 (no retry for a missing collection)", len(c.requests))
	}
}

func TestDeleteFaces_RetriesThrottling(t *testing.T) {
	c := &recordingCall{respond: func(n int, ids []string) (*rekognition.DeleteFacesOutput, error) {
		if n == 1 {
			return nil, &types.ThrottlingException{Message: aws.String("slow down")}
		}
		return &rekognition.DeleteFacesOutput{DeletedFaces: ids}, nil
	}}
	got, err := deleteFaces(context.Background(), "col", []string{testFaceId(1)}, c.call)
	if err != nil {
		t.Fatalf("err = %v", err)
	}
	if len(c.requests) != 2 || len(got.Deleted) != 1 {
		t.Errorf("requests = %d, deleted = %v; want a retry then success", len(c.requests), got.Deleted)
	}
}

func TestDeleteFaces_OtherAWSErrorsAreWrappedNotRetried(t *testing.T) {
	c := &recordingCall{respond: func(int, []string) (*rekognition.DeleteFacesOutput, error) {
		return nil, &types.AccessDeniedException{Message: aws.String("no")}
	}}
	_, err := deleteFaces(context.Background(), "col", []string{testFaceId(1)}, c.call)
	var awsErr *types.AccessDeniedException
	if !errors.As(err, &awsErr) {
		t.Errorf("err = %v, want it to wrap AccessDeniedException", err)
	}
	if errors.Is(err, ErrCollectionNotFound) || errors.Is(err, ErrInvalidArgument) {
		t.Errorf("err = %v matched the wrong sentinel", err)
	}
	if len(c.requests) != 1 {
		t.Errorf("made %d AWS calls, want 1", len(c.requests))
	}
}

func TestDeleteFaces_FailureMidwayKeepsEarlierResults(t *testing.T) {
	n := MaxDeleteFacesPerRequest + 1
	ids := make([]string, n)
	for i := range ids {
		ids[i] = testFaceId(i)
	}
	c := &recordingCall{respond: func(k int, batch []string) (*rekognition.DeleteFacesOutput, error) {
		if k == 2 {
			return nil, &types.InvalidParameterException{Message: aws.String("bad")}
		}
		return &rekognition.DeleteFacesOutput{DeletedFaces: batch}, nil
	}}
	got, err := deleteFaces(context.Background(), "col", ids, c.call)
	if err == nil {
		t.Fatal("want an error from the second request")
	}
	if len(got.Deleted) != MaxDeleteFacesPerRequest {
		t.Errorf("Deleted = %d faces, want the first request's %d", len(got.Deleted), MaxDeleteFacesPerRequest)
	}
}

func TestDeleteFaces_StopsWhenContextCanceled(t *testing.T) {
	ctx, cancel := context.WithCancel(context.Background())
	cancel()
	c := &recordingCall{}
	_, err := deleteFaces(ctx, "col", []string{testFaceId(1)}, c.call)
	if !errors.Is(err, context.Canceled) {
		t.Errorf("err = %v, want context.Canceled", err)
	}
	if len(c.requests) != 0 {
		t.Errorf("made %d AWS calls, want 0", len(c.requests))
	}
}
