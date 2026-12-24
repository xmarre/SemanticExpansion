"""Select text tokens by their role and combine the tokens of two prompts.

Swap prompts have the form ``<generic>``, ``<generic>, <addition>`` or ``<addition>,\\n<generic>``. The encoder is causal,
so the first two forms have equal encoder states for the generic words. In the third form the generic words can read the
addition. The line break keeps their tokens equal to those of the generic prompt. Three token groups hold every
difference between two prompts:

* ``category``: the generic words. Without a leading addition they are equal at the encoder output, and they can differ
  after the first refiner block.
* ``name``: the addition with its comma. Absent in the generic prompt.
* ``suffix``: the 5 template tokens after the prompt, which can read the whole prompt.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import torch

TEXT_LEN = 512
SUFFIX_LEN = 5
GROUPS = ("category", "name", "suffix")
NAME_FIRST_SEPARATOR = ",\n"


@dataclass(frozen=True)
class PromptRows:
    """Token counts of one prompt in the layout ``[generic | addition | padding | suffix]``.

    With ``name_first`` the addition comes before the generic words.
    """

    text: str
    n_category: int
    n_name: int
    text_len: int = TEXT_LEN
    name_first: bool = False

    def __post_init__(self) -> None:
        if self.n_category + self.n_name > self.text_len - SUFFIX_LEN:
            raise ValueError(f"{self.text!r} does not fit in {self.text_len} tokens")

    @classmethod
    def of(cls, tokenizer, prefix: str, generic: str, text: str) -> PromptRows:
        name_first = text.endswith(NAME_FIRST_SEPARATOR + generic)
        if text != generic and not name_first and not text.startswith(generic + ", "):
            raise ValueError(f"{text!r} must be {generic!r}, start with {generic + ', '!r} or end with it on a new line")
        head = list(tokenizer(prefix).input_ids)
        base, full = (list(tokenizer(prefix + t).input_ids) for t in (generic, text))
        if base[: len(head)] != head:
            raise ValueError(f"{generic!r} changes the tokens of the template before it")
        if name_first:
            words = base[len(head) :]
            if full[: len(head)] != head or full[len(full) - len(words) :] != words:
                raise ValueError(f"the tokens of {text!r} do not end with the tokens of {generic!r}")
            return cls(text, len(words), len(full) - len(base), name_first=True)
        if full[: len(base)] != base:
            raise ValueError(f"the tokens of {text!r} do not start with the tokens of {generic!r}")
        return cls(text, len(base) - len(head), len(full) - len(base))

    @property
    def count(self) -> int:
        return self.n_category + self.n_name + SUFFIX_LEN

    def rows(self, group: str) -> list[int]:
        end = self.n_category + self.n_name
        first = self.n_name if self.name_first else self.n_category
        leading, trailing = list(range(first)), list(range(first, end))
        return {
            "category": trailing if self.name_first else leading,
            "name": leading if self.name_first else trailing,
            "suffix": list(range(self.text_len - SUFFIX_LEN, self.text_len)),
        }[group]

    def mask(self) -> torch.Tensor:
        mask = torch.zeros(self.text_len, dtype=torch.bool)
        for group in GROUPS:
            mask[self.rows(group)] = True
        return mask


@dataclass(frozen=True)
class RowPlan:
    """Rows to write, the donor row for each, and the text mask after the edit.

    ``added`` marks written rows that were padding in the recipient, so they hold no usable recipient state.
    """

    select: torch.Tensor
    source: torch.Tensor
    added: torch.Tensor
    mask: torch.Tensor


def plan_rows(
    recipient: PromptRows, donor: PromptRows, groups: Sequence[str], into: str | None = None, last: int | None = None,
) -> RowPlan:  # fmt: skip
    """Take ``groups`` from the donor. ``("all",)`` takes every row and the donor mask.

    The transformer has no text order, so name tokens can use any free row. With ``into`` they replace the first rows of
    that recipient group instead, without their comma. Then the token count and the mask stay. ``last``
    keeps only the last tokens of the name.
    """
    if recipient.text_len != donor.text_len:
        raise ValueError("both prompts must have the same padded length")
    if last is not None and (tuple(groups) != ("name",) or not 0 < last < donor.n_name):
        raise ValueError(f"last selects some of {donor.n_name} name tokens, got {last} for {tuple(groups)}")
    before, source = recipient.mask(), torch.arange(recipient.text_len)
    if tuple(groups) == ("all",):
        select = torch.ones_like(before)
        return RowPlan(select, source, select & ~before, donor.mask())
    if not groups or not set(groups) <= set(GROUPS):
        raise ValueError(f"groups must be ('all',) or a selection of {GROUPS}, got {tuple(groups)}")
    select, mask = torch.zeros_like(before), before.clone()
    if into is not None:
        slots, new = recipient.rows(into), donor.rows("name")[1:][-(last or 0) :]
        if tuple(groups) != ("name",) or not 0 < len(new) <= len(slots):
            raise ValueError(f"only name tokens can replace {into} tokens, and {len(new)} must fit in {len(slots)}")
        select[slots[: len(new)]] = True
        source[slots[: len(new)]] = torch.tensor(new, dtype=torch.long)
        return RowPlan(select, source, select & ~before, mask)
    for group in groups:
        old, new = recipient.rows(group), donor.rows(group)
        new = new[-last:] if last is not None else new
        if group == "name":
            free = range(recipient.n_category + recipient.n_name, recipient.text_len - SUFFIX_LEN)
            slots = [*old, *free][: len(new)]
            if len(slots) < len(new):
                raise ValueError("not enough padding rows for the added tokens")
            mask[old] = False
        elif len(old) != len(new):
            raise ValueError(f"{group}: {len(old)} recipient tokens and {len(new)} donor tokens")
        else:
            slots = old
        select[slots] = True
        source[slots] = torch.tensor(new, dtype=torch.long)
        mask[slots] = True
    return RowPlan(select, source, select & ~before, mask)


def stack_plans(plans: Sequence[RowPlan]) -> RowPlan:
    """Combine one plan per sample into tensors with a batch axis."""
    return RowPlan(*(torch.stack([getattr(p, name) for p in plans]) for name in ("select", "source", "added", "mask")))
