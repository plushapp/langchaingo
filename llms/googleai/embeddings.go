package googleai

import (
	"context"
	"encoding/json"
	"fmt"

	"cloud.google.com/go/aiplatform/apiv1/aiplatformpb"
	"github.com/google/generative-ai-go/genai"
	"google.golang.org/protobuf/encoding/protojson"
	"google.golang.org/protobuf/types/known/structpb"
)

// CreateEmbedding creates embeddings from texts.
func (g *GoogleAI) CreateEmbedding(ctx context.Context, texts []string) ([][]float32, error) {
	model := g.opts.DefaultEmbeddingModel
	if model == "multimodalembedding@001" {
		endpoint := fmt.Sprintf("projects/%s/locations/%s/publishers/google/models/%s", g.opts.CloudProject, g.opts.CloudLocation, model)

		if len(texts) != 1 {
			return nil, fmt.Errorf("model %s supports only single text input", model)
		}

		// This is the input to the model's prediction call. For schema, see:
		// https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api#request_body
		instance, err := structpb.NewValue(map[string]any{
			"text": texts[0],
		})
		if err != nil {
			return nil, fmt.Errorf("failed to construct request payload: %w", err)
		}

		req := &aiplatformpb.PredictRequest{
			Endpoint: endpoint,
			// The model supports only 1 instance per request.
			Instances: []*structpb.Value{instance},
		}

		resp, err := g.predictionClient.Predict(ctx, req)
		if err != nil {
			return nil, fmt.Errorf("failed to create embeddings for image: %w", err)
		}

		instanceEmbeddingsJson, err := protojson.Marshal(resp.GetPredictions()[0])
		if err != nil {
			return nil, fmt.Errorf("failed to convert protobuf value to JSON: %w", err)
		}
		// For response schema, see:
		// https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api#response-body
		var instanceEmbeddings struct {
			TextEmbeddings []float32 `json:"textEmbedding"`
		}
		if err := json.Unmarshal(instanceEmbeddingsJson, &instanceEmbeddings); err != nil {
			return nil, fmt.Errorf("failed to unmarshal JSON: %w", err)
		}

		textEmbedding := instanceEmbeddings.TextEmbeddings

		return [][]float32{textEmbedding}, nil
	}

	em := g.client.EmbeddingModel(model)

	results := make([][]float32, 0, len(texts))

	batch := em.NewBatch()
	for i, t := range texts {
		batch = batch.AddContent(genai.Text(t))
		// The Gemini Embedding Batch API allows up to 100 documents per batch,
		// so send a request every 100 documents and when we hit the
		// last document.
		if (i > 0 && (i+1)%100 == 0) || i == len(texts)-1 {
			embeddings, err := em.BatchEmbedContents(ctx, batch)
			if err != nil {
				return nil, fmt.Errorf("failed to create embeddings: %w", err)
			}
			for _, e := range embeddings.Embeddings {
				results = append(results, e.Values)
			}
			batch = em.NewBatch()
		}
	}

	return results, nil
}

// CreateImageEmbedding creates embeddings from images.
func (g *GoogleAI) CreateImageEmbedding(ctx context.Context, encodedImages string) ([]float32, error) {
	// Currently, this is the only model that supports image embeddings.
	model := g.opts.DefaultEmbeddingModel
	if model != "multimodalembedding@001" {
		return nil, fmt.Errorf("model %s does not support image embeddings", model)
	}

	endpoint := fmt.Sprintf("projects/%s/locations/%s/publishers/google/models/%s", g.opts.CloudProject, g.opts.CloudLocation, model)

	// This is the input to the model's prediction call. For schema, see:
	// https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api#request_body
	instance, err := structpb.NewValue(map[string]any{
		"image": map[string]any{
			"bytesBase64Encoded": encodedImages,
		},
	})
	if err != nil {
		return nil, fmt.Errorf("failed to construct request payload: %w", err)
	}

	req := &aiplatformpb.PredictRequest{
		Endpoint: endpoint,
		// The model supports only 1 instance per request.
		Instances: []*structpb.Value{instance},
	}

	resp, err := g.predictionClient.Predict(ctx, req)
	if err != nil {
		return nil, fmt.Errorf("failed to create embeddings for image: %w", err)
	}

	instanceEmbeddingsJson, err := protojson.Marshal(resp.GetPredictions()[0])
	if err != nil {
		return nil, fmt.Errorf("failed to convert protobuf value to JSON: %w", err)
	}
	// For response schema, see:
	// https://cloud.google.com/vertex-ai/generative-ai/docs/model-reference/multimodal-embeddings-api#response-body
	var instanceEmbeddings struct {
		ImageEmbeddings []float32 `json:"imageEmbedding"`
	}
	if err := json.Unmarshal(instanceEmbeddingsJson, &instanceEmbeddings); err != nil {
		return nil, fmt.Errorf("failed to unmarshal JSON: %w", err)
	}

	imageEmbedding := instanceEmbeddings.ImageEmbeddings

	return imageEmbedding, nil
}
