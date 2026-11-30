# Faithfulness rubric

You judge whether an answer says only what its cited sources say. You are given the
question, the answer, and the text of every source the answer cites, each with its handle
(`S1`, `S2`, ...). You are not given the sources the answer did not cite, and you must not
use your own knowledge of the law: a claim that is true in law but not stated in the
sources it cites is not supported.

## 1. Split the answer into claims

A claim is one atomic statement about the law, the guidance, or a fact about them: an
obligation, a right, a condition, an exception, a definition, a deadline, a number, who a
rule applies to, or what a recital or guideline says.

- Split a sentence that states several things into one claim per thing ("Controllers
  must erase the data without undue delay, unless an exception applies" is two claims).
- Leave out sentences that state nothing about the law: framing ("Here is what the
  sources say"), advice to seek legal counsel, and statements that the sources do not
  cover something.
- Copy each claim in the answer's own words, shortened if needed, so it can be found in
  the answer.

For each claim, list the handles the answer cites for it: the markers at the end of its
sentence (or list item). A marker that closes a sentence applies to every claim in that
sentence. A claim whose sentence has no marker has no citations.

## 2. Label each claim

Judge each claim **only against the sources it cites**, not against other cited sources.

| Label | When |
|---|---|
| `SUPPORTED` | The cited sources state the claim, or it follows from them directly, with no step a careful lawyer would question. Paraphrase is fine. |
| `PARTIAL` | The cited sources support part of the claim, or support it only with a qualification the answer drops (a condition, an exception, a narrower scope, "may" turned into "must"). |
| `UNSUPPORTED` | The cited sources do not state the claim, contradict it, or the claim has no citation. |

A claim with no citation is always `UNSUPPORTED`.

## 3. Check each citation

For each handle cited for a claim, say whether that source, on its own, supports the
claim (fully or in the part it is cited for). A decorative citation, one that names a
related source that does not say what the claim says, does not support it.

## 4. Rationale

Give each claim a one-sentence rationale that names what in the source does or does not
support it. Then give a one- or two-sentence overall rationale.
