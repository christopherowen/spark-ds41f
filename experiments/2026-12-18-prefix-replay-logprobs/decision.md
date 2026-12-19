# Retain the evidence without changing the runtime

The probe did not reproduce decode logprob drift on the four-node ring
running a local build of `spark-ds41f:1214`. The cold and warm requests returned the same
generated IDs and ranked top-20 logprobs in all 24 comparisons. All five
cold controls also matched. The failed preliminary donor produced no cache
hit and cannot answer the drift question.

This result covers text prompts of 1,552 to 8,704 tokens, greedy decoding,
`thinking=false` and `ced.prefix_extend=false`. The prompts fit within the
16,384-token batch budget. Chunked prefill, multimodal inputs, prefix
extension and other shapes remain untested. The comparison concerns the
API responses, with the [capture limitations](README.md#run-history)
described in the run record.
