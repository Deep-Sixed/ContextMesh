# Benchmarks — does the graph walk answer correctly, and at what cost?

```bash
python -m contextmesh bench                       # this repo's docs suite
python -m contextmesh bench --suite my-suite.json --json result.json
```

## Why this exists

The number this project has quoted is "60 tokens against 7,300 flat". The
"flat" side is `Walker.tokens_flat`: **40 claims sampled by a hash of the
question, plus 160 tokens of window each**. That is about 6,400 tokens of
window before a single claim is counted, and the same budget whatever the
question asks. It is not a retriever, nothing checks whether those 40 claims
hold the answer, and nothing checked whether the walk's own answer was right.
So the ratio measured a budget, not a result.

This benchmark asks labelled questions and scores every method on the same
two things: **was the answer right**, and **what did it cost**.

## Method

**Corpus.** This repository's own Markdown: 12 files, 835 claims. It is real
documentation written to explain the project, not text written for the test.
`docs/BENCHMARKS.md` itself is excluded, because it quotes the questions.
Every result records a fingerprint of the exact files it ran on.

**Questions** (`bench/contextmesh-docs.json`):
- **32 answerable questions.** Each names the file(s) a correct answer comes
  from and phrases a correct answer contains.
- **8 out-of-scope questions** (refund policies, the 2018 World Cup, …). For
  these, the right result is to refuse.

**Methods,** all answering from the same extracted claim sentences:

| Method | Answers with | Correct when | Refuses when |
|---|---|---|---|
| Graph walk | the walk's answer claim | it comes from an accepted file and contains an expected phrase | it dead-ends |
| BM25 top-k (k = 1, 3, 5) | the k best lexical matches | any of the k is correct | no word matches at all |
| Read everything | every claim | some extracted claim is correct | never |

**Cost** uses the walker's own counter for every method: `words × 1.3 + 8` per
text. The walk is charged for every node on its path, exactly as the walker
charges itself.

**Coverage.** A question is *covered* when some extracted claim answers it.
That is the ceiling for every method: a sentence the extractor dropped can't be
returned by any of them. Accuracy is reported both overall and against
coverage, so extraction gaps and retrieval misses stay separate.

The walk's answers don't depend on question order. The same answers come back
with a fresh walker per question and with the questions reversed.

## Results

Corpus `08c7e618fea20039`: 12 files, 835 claims, 27,683 tokens. 32 answerable
questions, 30 covered, 8 out of scope.

| Method | Correct | Of covered | Mean tokens / question | Out-of-scope refused |
|---|---|---|---|---|
| Graph walk | 16/32 (50%) | 16/30 (53%) | 56 | 5/8 |
| BM25 top-1 | 17/32 (53%) | 17/30 (57%) | 28 | 3/8 |
| BM25 top-3 | 21/32 (66%) | 21/30 (70%) | 88 | 3/8 |
| BM25 top-5 | 23/32 (72%) | 23/30 (77%) | 147 | 3/8 |
| Read everything | 30/32 (94%) | 30/30 (100%) | 27,683 | 0/8 |

The README's "flat" figure averaged about 7,720 tokens on the same questions.

The previous run of this suite (corpus `92c57aeb78f8236b`, 805 claims) had
the walk and BM25 top-1 tied at 17, with 29 questions covered. A
documentation review then changed the corpus: it added a sentence giving the
token formula with a verb, which made one more question answerable, and it
rewrote prose near two answers, which moved the rankings. The walk lost
"Is the RunLedger cryptographically authenticated?" to a neighbouring
sentence in the same file. That swing of one question either way is the
noise level of a 32-question suite.

## What it says

- **Against a real retriever, the token advantage is gone.** The walk spends
  about 56 tokens per question; BM25 top-1 spends 28 and gets one more right.
  BM25 top-3 gets 5 more questions right than the walk, for 88 tokens.
  "Roughly 120× fewer tokens" was a comparison with padding, not with search.
- **Accuracy is about the same as one keyword search.** The walk gets 16
  right and BM25 top-1 gets 17, and they are not nested. The walk alone
  answered "Which edges carry invalidation backwards?"; BM25 alone answered
  "What is an assumption rejected by?" and "Is the RunLedger cryptographically
  authenticated?".
- **The walk refuses better, but not reliably.** It refused 5 of the 8
  out-of-scope questions, where BM25 refused 3. It answered three it should
  have refused, and it never refused an in-scope question, even the 14 covered
  ones it got wrong. A wrong answer comes back looking like a right one, with
  a path.
- **Reading everything is the only way to reach the ceiling,** at about 490
  times the walk's cost.
- **The extractor loses answers before retrieval starts.** 2 of 32 questions
  have no correct claim at all:
  - "`supersedes` never deletes." is under four words;
  - "It never becomes an import, a callable…" uses a verb, *becomes*, that
    isn't on the extractor's list of assertive verbs.

What the walk does have that BM25 does not is the path: every answer comes with
the typed chain that justifies it, and the provenance, invalidation and
time-travel machinery behind that. This benchmark doesn't score any of that.
It scores only whether the right sentence comes back, and at what token cost.

## Code suite

`python -m contextmesh bench --suite bench/contextmesh-code.json` asks 18
questions answered by the docstrings and comments of `contextmesh/`, plus 6
out-of-scope ones. Corpus `6ba761c47b04ae7d`: 25 files, 980 claims.

| Method | Correct | Mean tokens / question | Out-of-scope refused |
|---|---|---|---|
| Graph walk | 13/18 (72%) | 77 | 6/6 |
| BM25 top-1 | 12/18 (67%) | 31 | 2/6 |
| BM25 top-3 | 15/18 (83%) | 96 | 2/6 |
| BM25 top-5 | 15/18 (83%) | 158 | 2/6 |
| Read everything | 18/18 (100%) | 33,138 | 0/6 |

The walk beats one keyword result by one question, trails three, and refuses
every out-of-scope question. BM25 refuses two.

**An earlier run showed the walk at 15/18, and the difference is worth
keeping on record.** That run treated every function name and every import as
a marked-up name, so generic words became entities: `field` (from
`dataclasses.field`), `read`, `json`, `graph`. Two answers were right only
through those hubs. "Is a stored ledger digest regenerated on load?" was
reached through `field`, because the answer says "not a *field* to be
regenerated". Code names are now marked only when they are distinctive as
written (dotted, snake_case, capitalised, or imported from the project), so
those false links and those two lucky answers are gone.

Read this suite with two caveats beyond the docs suite's:

- **Its questions were written by sampling the extracted claims.** Every
  answer is in a claim by construction (18/18 coverage), and the questions
  lean toward the sentences and vocabulary the extractor keeps. The docs
  suite, written from the documents, is the fairer of the two.
- **Its corpus is this project's own source, so it moves with the code.**
  Adding a docstring that says "with a capital" was enough to make BM25 stop
  refusing "What is the capital of Australia?". Compare methods within one
  run, where they all see the same corpus, rather than across runs. Numbers
  are always reported with the fingerprint they ran on.

Suites name the file types they cover (`corpus.suffixes`), so the docs suite
still reads only Markdown and text now that `.py` files are read by default.
Code ingestion did not change its results. Its fingerprint moves only when the
repo's Markdown does.

## Limits

- **One small corpus.** 12 files of single-sentence claims. Long-document
  corpora would change the token picture, as `ARCHITECTURE.md` already notes.
- **The questions and labels were written by the same author as the code,**
  with the corpus open. That biases them, in an unknown direction. Independent
  labelling on a second corpus is the obvious next step.
- **Scoring is lexical:** an expected phrase in an accepted file. A correct
  answer worded differently is scored wrong, and a sentence that merely
  repeats the phrase is scored right.
- **No language model reads the result.** Token counts measure what would be
  handed to one, not what it would conclude.
- **Graphify's "70× fewer tokens" is not tested here.** This measures
  ContextMesh only.

## Directions the results point to

1. **Use lexical search to seed the walk.** BM25 top-1 matches the walk's
   accuracy at half its cost, and they get different questions right.
2. **Teach the walk to refuse in-scope questions it can't answer.** For
   example, refuse below a relevance score. Right now it never does.
3. **Widen the extractor's verb test.** Two of 32 answers never became
   claims.
4. **Add independently labelled suites,** including a user's own notes folder.
