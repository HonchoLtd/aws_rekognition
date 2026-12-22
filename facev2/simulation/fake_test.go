package simulation

import (
	"context"
	"errors"
	"testing"

	"github.com/HonchoLtd/aws_rekognition/facev2"
)

func TestFakeFace_DeleteFaces(t *testing.T) {
	ctx := context.Background()
	f := NewFakeFace()
	index := func(person, collection string) string {
		t.Helper()
		faces, err := f.IndexFace(ctx, []byte(person), "img", collection)
		if err != nil || len(faces) != 1 {
			t.Fatalf("IndexFace(%s) = %v, %v", person, faces, err)
		}
		return faces[0].FaceId
	}
	alice1, alice2 := index("alice", "col"), index("alice", "col")
	other := index("bob", "other-col")

	got, err := f.DeleteFaces(ctx, "col", []string{alice1, alice1, other, "never-indexed"})
	if err != nil {
		t.Fatalf("DeleteFaces error: %v", err)
	}
	if len(got.Deleted) != 1 || got.Deleted[0] != alice1 {
		t.Errorf("Deleted = %v, want [%s]", got.Deleted, alice1)
	}
	if len(got.NotFound) != 2 || len(got.Failed) != 0 {
		t.Errorf("NotFound = %v, Failed = %v; want the other-collection and never-indexed faces as NotFound", got.NotFound, got.Failed)
	}

	// The deleted face no longer matches its sibling; the face in another
	// collection is untouched.
	matches, err := f.SearchFacesByFaceId(ctx, "col", alice2)
	if err != nil || len(matches) != 0 {
		t.Errorf("SearchFacesByFaceId(alice2) = %v, %v; want no matches after deleting alice1", matches, err)
	}
	if _, err := f.SearchFacesByFaceId(ctx, "other-col", other); err != nil {
		t.Errorf("face in another collection was affected: %v", err)
	}

	// Deleting again is harmless: the face is just reported as NotFound.
	again, err := f.DeleteFaces(ctx, "col", []string{alice1})
	if err != nil || len(again.NotFound) != 1 || len(again.Deleted) != 0 {
		t.Errorf("second delete = %+v, %v; want alice1 as NotFound", again, err)
	}

	if _, err := f.DeleteFaces(ctx, "", []string{alice2}); !errors.Is(err, facev2.ErrInvalidArgument) {
		t.Errorf("empty collection: err = %v, want ErrInvalidArgument", err)
	}
}
