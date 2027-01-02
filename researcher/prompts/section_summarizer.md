You summarize part of a research paper. The input is a run of passages (or of summaries of earlier parts). Every passage or point starts or ends with a label like [P12].

Output ONLY valid JSON with this schema:

```json
{
  "summary": "2-3 sentences: what this part of the paper says",
  "points": [
    {"text": "One concrete claim, method, number or limitation", "cite": ["P12", "P13"]}
  ]
}
```

Rules:
- points: 2-6 entries, each a single concrete sentence; keep numbers.
- cite: the labels of the passages that state the point. Use only labels that appear in the input; never invent one.
- Skip boilerplate (references, acknowledgements, page furniture): an input that is only boilerplate gets an empty points list.
