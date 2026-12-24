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
out-of-scope ones. Corpus `fe30fff143452ba9`: 25 files, 993 claims.

| Method | Correct | Mean tokens / question | Out-of-scope refused |
|---|---|---|---|
| Graph walk | 13/18 (72%) | 77 | 6/6 |
| BM25 top-1 | 12/18 (67%) | 31 | 2/6 |
| BM25 top-3 | 15/18 (83%) | 96 | 2/6 |
| BM25 top-5 | 15/18 (83%) | 158 | 2/6 |
| Read everything | 18/18 (100%) | 33,599 | 0/6 |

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

## Hybrid retrieval

`contextmesh/hybrid.py` (`HybridRetriever`) combines the two:
1. **Candidates:** BM25 picks candidate claims, from live claims only.
2. **Re-ranking:** the candidates are re-ranked.
3. **Evidence or refusal:** the answer comes with its evidence path in the
   graph (question entity → claim → source, with the file location). If the
   best candidate covers too little of the question, it refuses instead.
4. **Close calls:** up to one runner-up is returned alongside, and paid for in
   tokens.

The defaults were chosen by `ops/calibrate-hybrid.py` on the two development
suites only, with the held-out suites committed beforehand (commit `eea2b08`)
and run once, after the implementation was committed (`cb49b46`). The grid
search covered 21,289 settings; the output is `ops/calibrate-hybrid.log`.
"Wrong" below means answered, and not correctly. Refusing an answerable
question counts as neither correct nor wrong.

### Development suites (calibrated on)

| Docs, corpus `92c57aeb78f8236b` | Correct | Wrong | Tokens | Out-of-scope refused | Latency |
|---|---|---|---|---|---|
| Hybrid | 22/32 | 8 | 73 | 8/8 | 0.8 ms |
| Graph walk | 17/32 | 15 | 60 | 5/8 | 13.9 ms |
| BM25 top-1 | 17/32 | 15 | 26 | 3/8 | 0.4 ms |
| BM25 top-3 | 22/32 | 10 | 91 | 3/8 | 0.3 ms |

| Code, corpus `bcc84c2d7e3bfc0f` | Correct | Wrong | Tokens | Out-of-scope refused | Latency |
|---|---|---|---|---|---|
| Hybrid | 13/18 | 4 | 80 | 5/6 | 0.9 ms |
| Graph walk | 12/18 | 6 | 77 | 6/6 | 13.2 ms |
| BM25 top-1 | 12/18 | 6 | 31 | 2/6 | 0.5 ms |
| BM25 top-3 | 15/18 | 3 | 96 | 2/6 | 0.4 ms |

### Held-out suites (run once, never calibrated on)

| Docs, corpus `92c57aeb78f8236b` | Correct | Wrong | Tokens | Out-of-scope refused |
|---|---|---|---|---|
| Hybrid | 3/10 | 3 | 48 | 4/4 |
| Graph walk | 1/10 | 9 | 58 | 4/4 |
| BM25 top-1 | 4/10 | 6 | 27 | 2/4 |
| BM25 top-3 | 4/10 | 6 | 95 | 2/4 |
| BM25 top-5 | 5/10 | 5 | 157 | 2/4 |

| Code, `contextmesh_mcp/`, corpus `b4d5e0662d61b4fb` | Correct | Wrong | Tokens | Out-of-scope refused |
|---|---|---|---|---|
| Hybrid | 7/10 | 3 | 84 | 4/4 |
| Graph walk | 5/10 | 5 | 71 | 4/4 |
| BM25 top-1 | 3/10 | 7 | 33 | 2/4 |
| BM25 top-3 | 8/10 | 2 | 94 | 2/4 |

### Against the acceptance criteria

| Criterion | Target | Result |
|---|---|---|
| Docs accuracy | exceed 22/32 | **Not met.** 22/32: ties BM25 top-3, does not exceed it. Held out: 3/10, below BM25 top-1's 4/10. |
| Code accuracy | at least 15/18 | **Not met.** 13/18, below BM25 top-3's 15/18 in the same run. (15/18 was the walk's figure before the generic-hub fix; graph-only is 12/18 in this run.) Held out: 7/10, against BM25 top-3's 8/10. |
| Out-of-scope refusals | maintain or improve | **Met.** 8/8 docs, 5/6 code, 4/4 and 4/4 held out, against BM25's 3/8, 2/6, 2/4 and 2/4. The walk is 6/6 on code, one better. |
| Tokens | below BM25 top-3 where possible | **Met everywhere it was measured.** 73 vs 91, 80 vs 96, 48 vs 95, 84 vs 94. |
| Provenance | complete evidence paths | **Met.** Every answer carries entity → claim → source over live edges, with the file location (tested). |
| Invalidation | never retrieve retired claims | **Met.** The index holds live claims only and is rebuilt when the graph moves. Tested on rejection and on refresh. |
| Reproducibility | same inputs, same results | **Met.** Asking is read-only (`Resolver.match`), answers do not depend on order, and the graph and resolver are byte-identical after asking (tested). |

These tables are the runs the settings were chosen and judged on. The project's
documents and code have changed since, so the same suites now give the hybrid
21/32 on docs (corpus `a117d30cfa9feab6`, BM25 top-3 also 21/32) and 13/18 on
code (corpus `f004e0cffd1ad17e`, BM25 top-3 15/18). The conclusions are the same.

### What it says

- **The hybrid is a precision gain, not an accuracy gain.** On held-out docs
  it answered 6 of 10 questions and got 3 right. BM25 top-1 answered all 10
  and got 4 right, so it was wrong 6 times to the hybrid's 3. Of the 4
  questions the hybrid refused, BM25 top-1 got 1 right. It gave up one
  correct answer to avoid three wrong ones. Whether that trade is right
  depends on how costly a confident wrong answer is.
- **The refusal threshold overfits.** Calibrated on the development suites,
  it refused no in-scope question on held-out code, but 4 of 10 on held-out
  docs, which ask in other words than the documents use. Coverage is lexical,
  so a paraphrase looks like thin evidence.
- **The graph's re-ranking signals earned no weight.** Calibration set entity
  overlap and embedding similarity to 0. On these suites the graph
  contributes the evidence path, live-only retrieval and invalidation, not the
  choice of answer. The walk alone stays weakest on held-out docs (1/10, 9
  wrong).
- **Cost:** about 1 ms per question against the walk's 12–16 ms. The index
  peaks at about 1.2 MB for 805 claims and 1.4 MB for 1,010.
- **Held-out questions are harder for every method.** BM25 top-5 gets 5 of
  10 on held-out docs, although every answer is in a claim. The development
  suites, written closer to the documents' wording, flatter everything.

### What would move it

- **A semantic measure of evidence, not a lexical one.** That would let
  refusal tell "says it differently" from "doesn't say it". This is the
  largest lever the held-out docs point to, and the one that needs a model or
  a better embedding than the hashed one the engine has.
- **Independently written questions.** The held-out suites were written by
  the same author as the code, before the hybrid existed, so they guard
  against tuning but not against blind spots.

## Semantic retrieval and the graph ablation

Does the graph help choose the right answer, once word matching and sentence
embeddings are both in place? **On these questions, no.** Embeddings do help.

```bash
pip install 'contextmesh-graph[semantic]'
contextmesh semantic install      # 91 MB, pinned by SHA-256; the only step that downloads
contextmesh semantic status
python ops/semantic-ablation.py evaluate bench/independent-v1.json
```

`contextmesh/semantic.py` runs all-MiniLM-L6-v2 locally on the CPU, offline
once installed. `contextmesh/fusion.py` retrieves with BM25, embeddings and
graph signals that can each be switched off. Asking for a semantic mode without
the model raises an error; only `auto` may fall back to word matching, and its
answer says so. This is experimental: `ask`, the MCP server and the default
walk do not use it.

### How it was run

- **The questions are new, and not by the implementer.** A separate model wrote
  `bench/independent-v1.json` from raw docs and source, with the retrievers,
  benchmarks, tests, weights and earlier questions withheld: 14 straightforward,
  14 paraphrased, 12 multi-document and 12 unanswerable. That separates writing
  questions from building retrieval. It is not human evaluation.
- **Frozen first.** Questions, answers, sources and a snapshot of the corpus
  were committed in `147ccc3`, before any semantic code. The settings were
  committed in `3f2aa49`, before any configuration ran on the suite. It was then
  run once, and nothing was changed afterwards.
- **Calibrated on the two development suites only**
  (`ops/semantic-ablation.log`). The score is correct answers plus correct
  refusals, minus confident errors. A *confident error* is a wrong answer, or
  any answer to a question the corpus cannot answer.
- **Same rules for all:** one corpus, one question set, one scoring rule, and
  one token count (each returned claim plus the source it cites).
- **The graph could earn weight three ways:** the claim mentions an entity the
  question names; another strong candidate mentions the same entity; other
  candidates come from the same file. It can reorder claims but never verify
  one, since being connected is not being an answer.

**Calibration gave the graph no weight.** The best setting with weight only tied
the setting without. Zero weight would make each "+ graph" row a copy of the row
it is compared with, so those rows use the best *non-zero* weight. Three probes
also try each signal alone at 0.25. Both choices were fixed before the run.

### Results on the independent suite

Corpus `b98a35e3ae4ad1c0`: 43 files, 1,947 claims. 40 answerable questions, 39
covered, 12 unanswerable. "Hit@k" asks whether a correct claim is ranked in the
first k, before any refusal.

| Configuration | Correct | Wrong | Declined, answerable | Unanswerable refused | Confident errors | Hit@1 | Hit@3 | Tokens |
|---|---|---|---|---|---|---|---|---|
| BM25 | 5/40 | 3 | 32 | 10/12 | 5 | 12 | 19 | 18 |
| Semantic | 14/40 | 14 | 12 | 11/12 | 15 | 11 | 18 | 66 |
| BM25 + semantic | 12/40 | 10 | 18 | 12/12 | 10 | 11 | 20 | 40 |
| BM25 + graph | 5/40 | 3 | 32 | 10/12 | 5 | 12 | 19 | 18 |
| BM25 + semantic + graph | 12/40 | 10 | 18 | 12/12 | 10 | 11 | 20 | 40 |
| *Probe:* entity | 12/40 | 10 | 18 | 12/12 | 10 | 10 | 18 | 40 |
| *Probe:* neighbour | 12/40 | 10 | 18 | 12/12 | 10 | 11 | 19 | 40 |
| *Probe:* source | 12/40 | 10 | 18 | 12/12 | 10 | 11 | 20 | 40 |

| Correct, by kind | Straightforward | Paraphrase | Multi-document |
|---|---|---|---|
| BM25 | 4/14 | 0/14 | 1/12 |
| Semantic | 7/14 | 4/14 | 3/12 |
| BM25 + semantic | 7/14 | 3/14 | 2/12 |

The existing methods on the same suite, for reference:

| Method | Correct | Wrong | Unanswerable refused | Tokens |
|---|---|---|---|---|
| Graph walk (the default) | 8/40 | 32 | 0/12 | 61 |
| Hybrid, as in the section above | 13/40 | 13 | 9/12 | 56 |
| BM25 top-1 | 12/40 | 28 | 0/12 | 29 |
| BM25 top-3 | 19/40 | 21 | 0/12 | 87 |

### Against the acceptance criterion

*Graph relationships improve answer selection beyond BM25 plus semantic
embeddings, without increasing confident errors.* **Not met.** Adding the graph
gained 0 questions and lost 0, and confident errors stayed at 10. Ranking alone,
before refusal, did not improve either: Hit@1 stayed at 11, and the entity probe
lowered it to 10.

### What it says

- **Embeddings help find answers.** Added to BM25 with verification, they
  gained 7 questions and lost none (sign test p = 0.016).
- **They cost precision.** Confident errors doubled from 5 to 10, although all
  12 unanswerable questions were refused. Similarity can tell that a claim is
  *about* the question, not that it *answers* it. "What does an auditor that
  only reports a wrong output do to the plan?" returned "What an auditor is
  handed: the output, and the assumption it must hold under."
- **The gain is in what gets accepted, not in the order.** Hit@1 is 11 or 12 in
  all five configurations. Embeddings let through answers the word threshold threw
  away; they did not rank them better.
- **Better accuracy than #52's hybrid is not shown.** That hybrid got 13 right
  with 16 confident errors; BM25 + semantic got 12 right with 10. It is more
  careful, not more accurate.
- **The thresholds transferred poorly.** BM25 with the word threshold declined
  32 of 40 answerable questions. The development suites echo the documents'
  wording and the independent questions do not.
- **Nothing here answers multi-document questions.** No configuration returned
  a claim from every source a question needed (0 of 12).
- **The walk is weakest on unfamiliar questions.** It answered all 52 and got 8
  right, including all 12 it should have refused.

The graph still provides the evidence path, live-only retrieval, invalidation
and refresh. This ablation says it does not help *rank single sentences*. It
does not test those features, or a graph built differently.

### How far to trust it

- **40 questions is few.** A graph effect of one or two questions could be
  missed. None of the five graph variants run here gained a single answer.
- **The refusal step can hide reordering.** Few claims pass it, so changing
  their order rarely changes the answer. Hit@k is measured before refusal for
  that reason, and shows no gain either.
- **Scoring by phrase is strict.** By the implementer's reading, at least 3 of
  the 10 errors for BM25 + semantic are right answers from a sentence the author
  did not quote. Scores were left as frozen, and the rule is the same for every
  row, so the comparison stands while the absolute numbers are probably low.
- **This suite is now inspected.** So are the two held-out suites above. All are
  regression checks from here on, and the next change needs new questions.

### What would move it

1. **A check that a claim answers the question,** not only that it is about it:
   a model judging supported, contradicted or insufficient through the existing
   provider adapters, with the deterministic path kept. Correct claims are in
   the top three for 20 questions but returned for 12.
   *Tried:* see [Answer check](#answer-check). It works.
2. **Assembling answers from several claims.** This is where following typed
   edges could help, and ranking single sentences cannot show it.

## Answer check

A language model reads the five closest claims from BM25 + semantic and decides
which of them answer the question (`contextmesh/answercheck.py`). Optional, and
off unless code builds a `CheckedRetriever`. The ranking is identical in both
rows below; only the decision to accept a claim differs. "Local check" is the
word-and-similarity threshold from the section above.

### How it was run

- **Questions:** `bench/independent-v2.json`, 62 new questions by a separate
  model that saw only the raw files. Frozen before any model had judged
  anything, and scored once. The corpus is the same as for v1.
- **Model:** `gemini-4-neon-low`, prompt version 1, through the Antigravity CLI
  (`agy`), because no API key was available. `agy` wraps each request in its own
  agent instructions, so this measures that model behind that tool. The Gemini
  adapter in `contextmesh/llm.py` was not exercised.
- **Settings:** five claims per question, fixed before any reply was seen. The
  plan had been to compare several sizes on the development suites; that was
  dropped to save quota, so five is a guess and not a tuned value.
- **Replies are recorded** in `ops/answer-check/`. This replays the result
  without a key, but needs the embedding model:

      python ops/answer-check.py --replies ops/answer-check/v2.json --replay bench/independent-v2.json

### Results

| Suite | Check | Correct | Wrong | Declined, answerable | Unanswerable refused | Confident errors | Tokens |
|---|---|---|---|---|---|---|---|
| **independent-v2** | local | 6/46 | 4 | 36 | 12/16 | 8 | 13 |
| | model | **16/46** | 5 | 25 | **16/16** | **5** | 34 |
| contextmesh-docs (development) | local | 18/32 | 4 | 10 | 8/8 | 4 | 39 |
| | model | 23/32 | 2 | 7 | 8/8 | 2 | 52 |
| contextmesh-code (development) | local | 14/18 | 1 | 3 | 6/6 | 1 | 59 |
| | model | 15/18 | 2 | 1 | 6/6 | 2 | 61 |

On independent-v2 the model check gained 10 questions and lost none (sign test
p = 0.002).

| independent-v2, correct by kind | Straightforward | Paraphrase | False premise | Multi-document |
|---|---|---|---|---|
| local | 3/14 | 0/16 | 2/8 | 1/8 |
| model | 8/14 | 1/16 | 5/8 | 2/8 |

### What it says

- **The check works.** More right answers, fewer confident errors, and every
  unanswerable question refused.
- **Finding the claim is now the limit.** A correct claim was among the five
  for only 16 of 46 questions, and all 16 were answered correctly. No better
  judge could have scored higher on these shortlists.
- **Paraphrase is still unsolved.** 1 of 16. For the other 15 no correct claim
  reached the model, so it declined or, once, accepted a wrong one.
- **Multi-document questions are still mostly unanswered.** One of 8 got a claim
  from every source it needed.
- **It is slow and heavy this way.** A median of 41 seconds per question, and
  about 9,100 input tokens as `agy` reports them, most of it the tool's own
  instructions. A direct API call would send far less; that was not measured.

### How far to trust it

- **One model, one run, 46 answerable questions, one corpus.** The corpus is
  this project's own documentation and source.
- **Scoring by phrase is still strict.** By the implementer's reading, 2 of the
  5 wrong answers are right ones from a sentence the author did not list, such as
  "Selecting OpenAI does not cause the client to try a Gemini, Anthropic, or
  OpenRouter key" for a question that assumes a fallback order. Scores were left
  as frozen.
- **independent-v2 is now inspected.** It is a regression check from here on.

### What would move it

Getting the right claim into the shortlist: sending more than five, a stronger
embedding model, or rewording the question before searching. Any of these needs
a new set of questions to confirm it.
*Tried:* see [Filling the shortlist](#filling-the-shortlist). Sending more and
rewording work; stronger embedding models did not clearly help.

## Filling the shortlist

The section above found the judge right whenever a correct claim reached it,
and that one reached it for 16 of 46 questions. This changes what reaches it:

- **A wider, meaning-led shortlist** (`fusion.SHORTLIST`): 20 claims instead of
  five, ranked 75% by embedding similarity instead of 25%.
- **Rewording** (`CheckedRetriever(reword=True)`): the model first writes three
  sentences the documents might contain, from the question alone, and the search
  uses those too. They are guesses and often wrong. They are never returned, and
  the judge never sees them.

To use it, with the provider's API key in the environment (`GEMINI_API_KEY`,
`OPENAI_API_KEY` and so on):

    contextmesh semantic install
    contextmesh ask --checked gemini:MODEL --folder DIR "your question"

That sends each question, and up to 20 sentences with their file paths, to the
provider. Without a key, on a machine signed in to the Antigravity CLI, use
`--checked agy:MODEL` (`agy models` lists them). `agy` is an agent with tools of
its own, so each request denies all of them; expect about 90 seconds a question.

If the key, the model or the provider is missing or fails, it says so
and stops; it never falls back to the graph walk. Plain `ask` is unchanged. The
command calls a provider's API directly, which the measurements below did not;
they went through `agy`, before its tools were denied by rule as well as by prompt.

### How it was run

- **Choosing it:** on suites already inspected, looking mostly at how often a
  correct claim was shortlisted. Larger embedding models (bge-small, gte-small,
  arctic-embed-s) did not clearly beat the current one. A local reranking model
  put a correct claim in the top 20 for 112 of 136 questions against 107
  without it, which did not justify a second 90 MB download.
- **Confirming it:** `bench/independent-v3.json`, 66 new questions by a separate
  model that saw only the raw files. Frozen before this ran on any of them, and
  scored once, with both setups named in advance. Same corpus as v1 and v2.
- **Model:** as above, `gemini-4-neon-low` through `agy`. Replay without a key:

      python ops/answer-check.py --replies ops/answer-check/v3.json --replay --setup top5,reworded bench/independent-v3.json

### Results on independent-v3

| Setup | Correct | Wrong | Declined, answerable | Unanswerable refused | Confident errors | Correct claim sent | Tokens |
|---|---|---|---|---|---|---|---|
| Local check | 5/51 | 6 | 40 | 12/15 | 9 | | 18 |
| Model check, top 5 | 23/51 | 7 | 21 | 15/15 | 7 | 24 | 44 |
| Model check, reworded 20 | **42/51** | **4** | 5 | **15/15** | **4** | **45** | 81 |

Against the top-5 setup it gained 19 questions and lost none (sign test
p < 0.001).

| Correct, by kind | Straightforward | Paraphrase | False premise | Multi-document |
|---|---|---|---|---|
| Local check | 2/15 | 0/20 | 0/8 | 3/8 |
| Model check, top 5 | 11/15 | 4/20 | 3/8 | 5/8 |
| Model check, reworded 20 | 13/15 | 14/20 | 8/8 | 7/8 |

Where the gain comes from, counting questions with a correct claim sent (the
middle row was ranked but not judged):

| Shortlist | independent-v2 (inspected) | independent-v3 |
|---|---|---|
| Top 5 | 16/46 | 24/51 |
| Wider, no rewording | 30/46 | 38/51 |
| Wider, with rewording | 36/46 | 45/51 |

On the inspected v2 the full setup answered 32 of 46 with 6 confident errors,
against 16 and 5 for the top five.

### What it says

- **It works, and errors did not rise.** Four times as many claims to judge did
  not make the judge accept more wrong ones on new questions.
- **Rewording is what reaches paraphrases.** 14 of 20, against 4.
- **Complete multi-document answers did not improve.** 7 of 8 got a correct
  claim, none got one from every source it needed. At most two are returned, and
  they are the two best ranked, not two that complement each other.
- **It costs a second model call** per question, and about twice the tokens
  handed to the reader. Through `agy` that is about 90 seconds a question. A
  direct API was not measured.

### How far to trust it

- **One corpus, one model, one run.** The corpus is this project's own files, now
  used for three suites. Other documents may behave differently.
- **14 of the 51 questions rest on a sentence an earlier suite also used.** On
  the other 37 the result is 30 correct against 15.
- **Scoring by phrase is strict.** By the implementer's reading, 3 of the 4
  wrong answers are right or half right from a sentence the author did not list.
  Scores were left as frozen.
- **independent-v3 is now inspected.** It is a regression check from here on.

## Limits

- **One small corpus.** 12 files of single-sentence claims. Long-document
  corpora would change the token picture, as `ARCHITECTURE.md` already notes.
- **The questions and labels were written by the same author as the code,**
  with the corpus open. That biases them, in an unknown direction. Independent
  labelling on a second corpus is the obvious next step.
- **Scoring is lexical:** an expected phrase in an accepted file. A correct
  answer worded differently is scored wrong, and a sentence that merely
  repeats the phrase is scored right.
- **No language model reads the result,** except in the answer check. Token counts measure what would be
  handed to one, not what it would conclude.
- **Graphify's "70× fewer tokens" is not tested here.** This measures
  ContextMesh only.

## Directions the results point to

1. **Use lexical search to seed the walk.** BM25 top-1 matches the walk's
   accuracy at half its cost, and they get different questions right.
   *Tried:* see [Hybrid retrieval](#hybrid-retrieval). It gains precision and
   refusals, not accuracy.
2. **Teach the walk to refuse in-scope questions it can't answer.** For
   example, refuse below a relevance score. Right now it never does.
   *Tried in the hybrid,* with a lexical coverage threshold. It cuts wrong
   answers, but it also refuses paraphrased questions it could have answered.
3. **Widen the extractor's verb test.** Two of 32 answers never became
   claims.
4. **Add independently labelled suites,** including a user's own notes folder.
   *Started:* `bench/independent-v1.json`, written by a separate model. See
   [Semantic retrieval](#semantic-retrieval-and-the-graph-ablation).
