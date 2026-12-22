package facev2

// This file adds AWS Rekognition's DeleteFaces API: removing indexed faces
// from a collection.
//   - DeleteFaces: https://docs.aws.amazon.com/rekognition/latest/APIReference/API_DeleteFaces.html
//
// Deleting is idempotent at AWS's end — a face that is already gone doesn't
// fail the request — so retrying a throttled call, or re-running a whole
// cleanup, is always safe.
//
// AWS's response lists the faces it deleted and, in theory, the ones it
// couldn't delete with a reason. In practice (checked against real AWS,
// December 2026) a face ID that isn't in the collection appears in NEITHER
// list rather than as FACE_NOT_FOUND. Since AWS deletes every listed face
// that exists, a face it stays silent about isn't in the collection, and is
// reported as NotFound.

import (
	"context"
	"errors"
	"fmt"
	"regexp"
	"strings"
	"time"

	"github.com/aws/aws-sdk-go-v2/aws"
	"github.com/aws/aws-sdk-go-v2/service/rekognition"
	"github.com/aws/aws-sdk-go-v2/service/rekognition/types"
)

// MaxDeleteFacesPerRequest is the most face IDs AWS accepts in one
// DeleteFaces request. DeleteFaces splits longer lists into several
// requests on its own.
const MaxDeleteFacesPerRequest = 4096

// Errors DeleteFaces returns, for errors.Is. The AWS error underneath (when
// there is one) stays reachable with errors.As.
var (
	// ErrInvalidArgument means the call was rejected before reaching AWS:
	// an empty collection ID, or a face ID that isn't an AWS face ID.
	// Nothing was deleted.
	ErrInvalidArgument = errors.New("facev2: invalid argument")
	// ErrCollectionNotFound means the collection doesn't exist. Nothing was
	// deleted by the request that hit it. Whether that counts as success
	// ("the faces are gone anyway") or a misconfiguration (a wrong
	// collection ID) is the caller's call.
	ErrCollectionNotFound = errors.New("facev2: collection not found")
)

// Reasons AWS gives for a face it didn't delete. Other values may appear
// if AWS adds them; they land in DeleteFacesResult.Failed unchanged.
const (
	DeleteReasonFaceNotFound     = string(types.UnsuccessfulFaceDeletionReasonFaceNotFound)               // "FACE_NOT_FOUND"
	DeleteReasonAssociatedToUser = string(types.UnsuccessfulFaceDeletionReasonAssociatedToAnExistingUser) // "ASSOCIATED_TO_AN_EXISTING_USER"
)

// DeleteFacesResult sorts every requested face ID (after removing
// duplicates) into exactly one of three lists.
type DeleteFacesResult struct {
	// Deleted are the faces this call removed from the collection.
	Deleted []string `json:"deleted"`
	// NotFound are faces that weren't in the collection: already deleted,
	// indexed into a different collection, or never indexed (AWS either
	// says FACE_NOT_FOUND or doesn't mention the face; see the file
	// comment). The end state is the same as Deleted, so most callers can
	// treat them as done.
	NotFound []string `json:"not_found"`
	// Failed are faces still in the collection, with AWS's reasons.
	Failed []FaceDeletionFailure `json:"failed"`
}

// FaceDeletionFailure is a face AWS refused to delete.
type FaceDeletionFailure struct {
	FaceId string `json:"face_id"`
	// Reasons are AWS's UnsuccessfulFaceDeletionReason values, e.g.
	// ASSOCIATED_TO_AN_EXISTING_USER: the face belongs to an AWS
	// Rekognition User and must be disassociated from it first (facev2
	// itself never creates AWS Users, so this only happens to collections
	// another tool also writes to).
	Reasons []string `json:"reasons"`
	// UserId is the AWS Rekognition User the face is associated with, when
	// that's the reason.
	UserId string `json:"user_id,omitempty"`
}

// faceIdPattern is AWS's documented format for a FaceId.
var faceIdPattern = regexp.MustCompile(`^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$`)

// DeleteFaces removes faceIds from collectionId.
//
// Every requested face ID ends up in exactly one of the result's lists. A
// face AWS couldn't delete is NOT an error: it is reported in
// result.Failed (or result.NotFound), and err is nil.
//
// err is non-nil only when a request failed as a whole:
//   - ErrInvalidArgument (empty collection ID, malformed face ID): checked
//     before any AWS call, so nothing was deleted.
//   - ErrCollectionNotFound: the collection doesn't exist.
//   - any other AWS error (access denied, still throttled after retries,
//     ...), or ctx's error if it was canceled.
//
// Lists longer than MaxDeleteFacesPerRequest are sent as several requests,
// in order. If one of them fails, the result still holds what the earlier
// requests deleted; faces from the failed request onward are untouched and
// appear in no list. So on error, inspect the result before retrying —
// or simply retry the whole call, which is safe (see the file comment).
//
// An empty faceIds makes no AWS call and returns an empty result.
func (r *rekognitionFaceIndexer) DeleteFaces(ctx context.Context, collectionId string, faceIds []string) (DeleteFacesResult, error) {
	return deleteFaces(ctx, collectionId, faceIds, func(ctx context.Context, input *rekognition.DeleteFacesInput) (*rekognition.DeleteFacesOutput, error) {
		return r.client.DeleteFaces(ctx, input)
	})
}

// deleteFacesCall is the one AWS call deleteFaces makes, split out so the
// batching, retry and result handling can be tested without AWS.
type deleteFacesCall func(ctx context.Context, input *rekognition.DeleteFacesInput) (*rekognition.DeleteFacesOutput, error)

func deleteFaces(ctx context.Context, collectionId string, faceIds []string, call deleteFacesCall) (DeleteFacesResult, error) {
	result := DeleteFacesResult{Deleted: []string{}, NotFound: []string{}, Failed: []FaceDeletionFailure{}}

	ids, err := validateDeleteArgs(collectionId, faceIds)
	if err != nil {
		return result, err
	}

	for start := 0; start < len(ids); start += MaxDeleteFacesPerRequest {
		if err := ctx.Err(); err != nil {
			return result, err
		}
		batch := ids[start:min(start+MaxDeleteFacesPerRequest, len(ids))]
		resp, err := deleteFacesBatch(ctx, collectionId, batch, call)
		if err != nil {
			return result, err
		}
		mergeDeleteFacesOutput(&result, batch, resp)
	}

	getLogger().Info("rekognition api call", "op", "DeleteFaces", "collection_id", collectionId,
		"requested", len(ids), "deleted", len(result.Deleted), "not_found", len(result.NotFound), "failed", len(result.Failed))
	for _, f := range result.Failed {
		getLogger().Warn("face not deleted", "collection_id", collectionId, "face_id", f.FaceId, "reasons", f.Reasons, "user_id", f.UserId)
	}
	return result, nil
}

// validateDeleteArgs rejects bad input up front, so a single malformed ID
// can't make AWS reject a whole request (AWS validates the full list and
// fails it with InvalidParameterException). Returns the IDs with duplicates
// removed, in their original order.
func validateDeleteArgs(collectionId string, faceIds []string) ([]string, error) {
	if strings.TrimSpace(collectionId) == "" {
		return nil, fmt.Errorf("%w: DeleteFaces: collectionId is empty", ErrInvalidArgument)
	}
	ids := make([]string, 0, len(faceIds))
	seen := make(map[string]bool, len(faceIds))
	var bad []string
	for _, id := range faceIds {
		if !faceIdPattern.MatchString(id) {
			bad = append(bad, fmt.Sprintf("%q", id))
			continue
		}
		if !seen[id] {
			seen[id] = true
			ids = append(ids, id)
		}
	}
	if len(bad) > 0 {
		return nil, fmt.Errorf("%w: DeleteFaces: %d malformed face ID(s): %s", ErrInvalidArgument, len(bad), strings.Join(bad, ", "))
	}
	return ids, nil
}

// collectionMissing stops withRetry from retrying a missing collection:
// isTransient treats ResourceNotFoundException as retryable (it can be the
// eventual-consistency gap right after CreateCollection), but a delete
// against a collection that doesn't exist should fail fast. It deliberately
// has no Unwrap, so withRetry's errors.As check can't see through it.
type collectionMissing struct{ err error }

func (c collectionMissing) Error() string { return c.err.Error() }

func deleteFacesBatch(ctx context.Context, collectionId string, batch []string, call deleteFacesCall) (*rekognition.DeleteFacesOutput, error) {
	input := &rekognition.DeleteFacesInput{CollectionId: aws.String(collectionId), FaceIds: batch}
	start := time.Now()
	var resp *rekognition.DeleteFacesOutput
	err := withRetry(ctx, defaultRetryPolicy, "DeleteFaces", func() error {
		var err error
		resp, err = call(ctx, input)
		var notFound *types.ResourceNotFoundException
		if errors.As(err, &notFound) {
			return collectionMissing{err}
		}
		return err
	})
	duration := time.Since(start)
	if err == nil {
		return resp, nil
	}

	var missing collectionMissing
	if errors.As(err, &missing) {
		getLogger().Warn("rekognition api call failed: collection not found", "op", "DeleteFaces", "collection_id", collectionId, "faces", len(batch), "duration_ms", duration.Milliseconds(), "error", missing.err)
		return nil, fmt.Errorf("facev2: DeleteFaces in %q: %w: %w", collectionId, ErrCollectionNotFound, missing.err)
	}
	getLogger().Error("rekognition api call failed", "op", "DeleteFaces", "collection_id", collectionId, "faces", len(batch), "duration_ms", duration.Milliseconds(), "error", err)
	return nil, fmt.Errorf("facev2: DeleteFaces in %q: %w", collectionId, err)
}

// mergeDeleteFacesOutput adds one response to result. Every ID in batch
// lands in exactly one list; one AWS reported in neither of its lists
// wasn't in the collection, so it is NotFound (see the file comment).
func mergeDeleteFacesOutput(result *DeleteFacesResult, batch []string, resp *rekognition.DeleteFacesOutput) {
	requested := make(map[string]bool, len(batch))
	for _, id := range batch {
		requested[id] = true
	}
	reported := make(map[string]bool, len(batch))
	if resp != nil {
		for _, id := range resp.DeletedFaces {
			if requested[id] && !reported[id] {
				reported[id] = true
				result.Deleted = append(result.Deleted, id)
			}
		}
		for _, u := range resp.UnsuccessfulFaceDeletions {
			id := aws.ToString(u.FaceId)
			if !requested[id] || reported[id] {
				continue
			}
			reported[id] = true
			reasons := make([]string, len(u.Reasons))
			for i, reason := range u.Reasons {
				reasons[i] = string(reason)
			}
			if len(reasons) == 1 && reasons[0] == DeleteReasonFaceNotFound {
				result.NotFound = append(result.NotFound, id)
				continue
			}
			result.Failed = append(result.Failed, FaceDeletionFailure{FaceId: id, Reasons: reasons, UserId: aws.ToString(u.UserId)})
		}
	}
	for _, id := range batch {
		if !reported[id] {
			result.NotFound = append(result.NotFound, id)
		}
	}
}
