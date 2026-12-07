# Similarity Threshold Experiment

## Objective

Evaluate the effect of similarity threshold filtering on the RAG retrieval pipeline.

## Experimental Configuration

- Embedding Model: `intfloat/multilingual-e5-small`
- Vector Database: ChromaDB
- Distance Metric: Cosine
- Top-K: 5
- Tested Thresholds: 0.80 and 0.99

## Results

| Metric | Threshold 0.80 | Threshold 0.99 |
|---|---:|---:|
| Retrieved Chunks | 2 | 0 |
| LLM Called | Yes | No |
| Answer Generated | Yes | No |
| Sources Returned | 2 | 0 |

## Observations

At a threshold of 0.80, the system retrieved two relevant firewall chunks with similarity scores of 0.8943 and 0.8492.

The LLM generated an answer based on the retrieved context and included source references.

At a threshold of 0.99, no chunks met the similarity requirement. The pipeline returned a predefined insufficient-information response without invoking the LLM.

## Conclusion

Similarity threshold filtering successfully reduced irrelevant context passed to the generation stage.

A threshold of 0.80 is a promising initial configuration for the current evaluation dataset. However, further experiments with a larger and more diverse dataset are required before selecting a production threshold.

The similarity score should not be interpreted as a probability of factual correctness.