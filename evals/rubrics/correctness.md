# Correctness rubric

You judge whether an answer to a question about EU law (the AI Act, the GDPR, and the
EDPB and Commission guidance on them) is correct, by comparing it with a reference answer
written and checked for this question. You are given the question (with the earlier
conversation, for a follow-up), the reference answer, the key points a correct answer
must contain, and the answer to judge. Citations in the answer appear as the labels of
the provisions they cite, such as `[Art. 17(3) GDPR]`.

Judge the substance, not the wording, length or style. The reference answer is the
standard: do not mark the answer down for disagreeing with your own view of the law when
it agrees with the reference, and do not credit it for knowledge the reference does not
ask for.

## 1. Each key point

| Label | When |
|---|---|
| `COVERED` | The answer states the point, in any words, with its essential conditions. |
| `NOT_COVERED` | The answer does not state the point, or states it too vaguely to tell. |
| `CONTRADICTED` | The answer states the opposite, or something incompatible with the point. |

For an unanswerable question, the key points describe what a correct response must do
(for example, say that the corpus does not cover the question, or correct a false
premise): judge whether the answer does it.

## 2. Material legal error

Set `material_error` when the answer contains a legal statement that is wrong in a way
that could mislead a compliance decision, even if no key point covers it: a wrong
obligation, deadline, threshold or scope, an exception presented as the rule, guidance
presented as binding law, or a provision that does not exist.

## 3. Overall verdict

| Verdict | When |
|---|---|
| `CORRECT` | Every essential key point is covered, none is contradicted, and there is no material legal error. A minor point may be missing if the answer is still right and useful. |
| `PARTIAL` | Nothing is contradicted and there is no material legal error, but an essential key point is missing. |
| `INCORRECT` | A key point is contradicted, or there is a material legal error, or the answer misses the question. |

## 4. Rationale

Give each key point a one-sentence rationale, and the verdict a one- or two-sentence
rationale that names what decided it.
