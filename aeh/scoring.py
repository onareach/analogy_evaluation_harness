"""Turn a model's next-token probabilities into a choice among options.

Three scoring methods, all built on one primitive: the teacher-forced
log-probability of a completion given a prompt (the decoder is fed the real
completion one token at a time and we read off the probability it assigned to
each token).  The model never chooses anything; it only rates text.  We choose.

  likelihood   mean log-probability per token of each verbalized option given
               the prompt.  Length-normalized so short options do not win by
               brevity.  Options are scored in isolation, so option ORDER cannot
               matter here; what is randomized is the demonstration draw.
  calibrated   likelihood minus the same quantity under a content-free prompt
               (the stem replaced by "N/A").  Removes what an option "costs"
               regardless of the question: word frequency, length effects,
               overlap with demonstrations, prompt-word copying.  This is the
               domain-conditional PMI of Holtzman et al. 2021.
  letter       the options are listed with letters and the model's probability
               of each letter is read off ("MMLU style").  This is the only
               method that requires the model to follow the instruction, so it
               is the secondary method and the one most exposed to forgetting
               after fine-tuning.  The listing is rotated so each option
               occupies each position once (or up to `rotations` times) and the
               probabilities are averaged, cancelling position bias.
               Skipped when an item has more than 26 options (SCAN).
"""

from __future__ import annotations

import string
from dataclasses import dataclass, field

import torch

from .datasets import Item
from .prompts import WordTemplate, StoryTemplate

LETTERS = string.ascii_uppercase


@dataclass
class ItemScores:
    """Everything the scorer computed for one item; serialized into the JSONL."""
    likelihood: list[float]
    calibrated: list[float] | None
    letter: list[float] | None
    option_tokens: list[int]
    pred: dict = field(default_factory=dict)      # method -> predicted option index

    def finalize(self) -> "ItemScores":
        for name in ("likelihood", "calibrated", "letter"):
            scores = getattr(self, name)
            if scores is not None:
                self.pred[name] = max(range(len(scores)), key=lambda i: scores[i])
        return self


class Scorer:
    def __init__(self, model, tokenizer, device, batch_size: int = 16,
                 max_prompt_tokens: int = 1024, max_option_tokens: int = 256):
        self.model, self.tok, self.device = model, tokenizer, device
        self.batch_size = batch_size
        self.max_prompt_tokens, self.max_option_tokens = max_prompt_tokens, max_option_tokens

    # ------------------------------------------------------------------ #
    # The primitive                                                      #
    # ------------------------------------------------------------------ #
    @torch.inference_mode()
    def logprobs(self, prompts: list[str], completions: list[str]) -> list[tuple[float, int]]:
        """(summed log-probability, token count) for each (prompt, completion) pair.
        Pairs are processed in chunks of batch_size."""
        out: list[tuple[float, int]] = []
        for lo in range(0, len(prompts), self.batch_size):
            p, c = prompts[lo:lo + self.batch_size], completions[lo:lo + self.batch_size]
            enc = self.tok(p, return_tensors="pt", padding=True, truncation=True,
                           max_length=self.max_prompt_tokens).to(self.device)
            labels = self.tok(c, return_tensors="pt", padding=True, truncation=True,
                              max_length=self.max_option_tokens).input_ids.to(self.device)
            labels[labels == self.tok.pad_token_id] = -100
            logits = self.model(**enc, labels=labels).logits
            lp = torch.log_softmax(logits.float(), dim=-1)
            picked = lp.gather(-1, labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            mask = labels != -100
            sums = (picked * mask).sum(-1)
            counts = mask.sum(-1)
            out.extend((float(s), int(n)) for s, n in zip(sums, counts))
        return out

    # ------------------------------------------------------------------ #
    # One item                                                           #
    # ------------------------------------------------------------------ #
    def score_item(self, item: Item, template: WordTemplate | StoryTemplate,
                   demo_draws: list[list[tuple]], methods: set[str],
                   rotations: int = 0) -> ItemScores:
        """`demo_draws` is a list of demonstration lists; zero-shot is [[]].
        Likelihood and calibrated scores are averaged over the draws.
        `rotations` is how many cyclic orderings the letter method averages
        over (0 = all n_options of them)."""
        n = item.n_options
        option_texts = [template.option_text(o, item.stem) for o in item.options]

        lik = [0.0] * n
        cal = [0.0] * n if "calibrated" in methods else None
        tokens: list[int] = []

        for demos in demo_draws:
            prompt = template.prompt(item.stem, demos)
            real = self.logprobs([prompt] * n, option_texts)
            tokens = [t for _, t in real]
            means = [s / t for s, t in real]
            for i in range(n):
                lik[i] += means[i] / len(demo_draws)
            if cal is not None:
                null_prompt = template.null_prompt(demos)
                null_texts = [template.null_option_text(o) for o in item.options]
                null = self.logprobs([null_prompt] * n, null_texts)
                for i in range(n):
                    cal[i] += (means[i] - null[i][0] / null[i][1]) / len(demo_draws)

        letter = None
        if "letter" in methods and n <= len(LETTERS):
            letter = self._letter_scores(item, template, option_texts,
                                         demo_draws[0], rotations or n)

        return ItemScores(likelihood=lik, calibrated=cal, letter=letter,
                          option_tokens=tokens).finalize()

    def _letter_scores(self, item: Item, template, option_texts: list[str],
                       demos: list[tuple], rotations: int) -> list[float]:
        """Average, over cyclic rotations of the listing, of the probability
        (normalized over the n letters) that the model assigns to each option's
        letter.  Demonstrations, if any, are the first draw's, rendered by the
        template; the listing itself is zero-shot in format."""
        n = len(option_texts)
        base = template.prompt(item.stem, demos)
        probs = [0.0] * n
        rotations = min(rotations, n)
        for r in range(rotations):
            order = [(i + r) % n for i in range(n)]           # option shown at position j is order[j]
            listing = "\n".join(f"{LETTERS[j]}. {option_texts[order[j]]}" for j in range(n))
            prompt = f"{base}\n{listing}\nAnswer:"
            lp = self.logprobs([prompt] * n, list(LETTERS[:n]))
            sums = torch.tensor([s for s, _ in lp])
            p = torch.softmax(sums, dim=0).tolist()           # restrict to the n letters
            for j in range(n):
                probs[order[j]] += p[j] / rotations
        return probs
