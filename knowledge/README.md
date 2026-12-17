# Knowledge base (synthetic)

These documents were **written for this demo project**. They imitate what a factory's maintenance manuals and
quality procedures look like, so the RAG pipeline can be built and evaluated. They are not from any real company.

- `manuals/*.md`: one manual per product line plus general quality procedures. Each `## XX-NN Title` section is
  one retrievable chunk; its ID (for example `MN-03`) is what answers cite.
- `eval_questions.jsonl`: 42 operator questions with the section IDs that answer them (`gold`).
  Four questions have no answer in the documents (`gold: []`): the system should say it does not know.
