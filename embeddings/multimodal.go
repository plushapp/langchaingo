package embeddings

import (
	"bytes"
	"context"
	"encoding/base64"
	"fmt"
	"net/http"
)

// NewEmbedder creates a new MultiModalEmbedder from the given MultiModalEmbedderClient, with
// some options that affect how embedding will be done.
func NewMultiModalEmbedder(client MultiModalEmbedderClient, opts ...Option) (*MultiModalEmbedderImpl, error) {
	impl, err := NewEmbedder(client, opts...)
	if err != nil {
		return nil, err
	}
	e := &MultiModalEmbedderImpl{
		EmbedderImpl: impl,
		client:       client,
	}
	return e, nil
}

// MultiModalEmbedder is the interface for creating vector embeddings from text and images.
type MultiModalEmbedder interface {
	Embedder

	// EmbedImage embeds image data (base64 encoded).
	EmbedImage(ctx context.Context, encodedImage string) ([]float32, error)
}

func EmbedImage(ctx context.Context, embedder MultiModalEmbedder, httpClient *http.Client, imageURL string) ([]float32, error) {
	// Fetch the image and encode it to base64
	downloadImageReq, err := http.NewRequest("GET", imageURL, nil)
	if err != nil {
		return nil, fmt.Errorf("failed to create HTTP request: %v", err)
	}

	// Set the User-Agent header
	downloadImageReq.Header.Set("User-Agent", "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/111.0.0.0 Safari/537.36")

	resp, err := httpClient.Do(downloadImageReq)
	if err != nil {
		return nil, fmt.Errorf("failed to fetch image: %w", err)
	}
	defer resp.Body.Close()

	var buf bytes.Buffer
	_, err = buf.ReadFrom(resp.Body)
	if err != nil {
		return nil, fmt.Errorf("failed to read image: %w", err)
	}

	base64Image := base64.StdEncoding.EncodeToString(buf.Bytes())

	return embedder.EmbedImage(ctx, base64Image)
}

type MultiModalEmbedderClient interface {
	EmbedderClient

	CreateImageEmbedding(ctx context.Context, encodedImages string) ([]float32, error)
}

type MultiModalEmbedderImpl struct {
	*EmbedderImpl

	client MultiModalEmbedderClient
}

func (mei *MultiModalEmbedderImpl) EmbedImage(ctx context.Context, encodedImage string) ([]float32, error) {
	emb, err := mei.client.CreateImageEmbedding(ctx, encodedImage)
	if err != nil {
		return nil, fmt.Errorf("error embedding image: %w", err)
	}

	return emb, nil
}
