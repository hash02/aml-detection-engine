# Session notes, 29 November 2026

Notes for the mixer work on PR 30 (`cursor/mixer-touch-known-flag-9716`). The 26 November notes are `docs/SESSION-NOTES-2026-11-26.md` on PR 29. That file is not on `main` or on this branch. The write-up with measured scores is `docs/mixer-touch-fix-2026-11.md`.

## Direction: placement vs layering exit

Sending into a mixer is placement (`mixer_deposit`, base 55). Receiving from a mixer is the layering exit (`mixer_withdraw`, base `55 * 1.3` = 71.5, which rounds to 72). Both stay red flags. The points stay separate.

The earlier labeler put every receiver of a mixer row into a withdrawer set. The mixer contract was that receiver on a deposit, so the deposit was relabeled a withdrawal. Direction is now per row, from which address is the mixer. The mixer contract is not stored as a customer wallet. A depositor's later sends stay deposits. A withdrawal customer's later receipts stay withdrawals.

Commit `234aa48`.

## `is_known_mixer` and `MX_DARK`

`662db9d` added the fetcher flag beside the `MX_DARK` country check. It did not replace that check. `71ededa` makes `infer_country` return `MX_DARK` for a known mixer sender. `scripts/blockscout_fetcher.py` imports that function and has no copy of its own.

How a row is read:

- Receiver address in the mixer roster: deposit. The sender, if not a mixer address, is the depositor.
- Sender address in the roster: withdrawal. The receiver, if not a mixer address, is the withdrawal customer.
- Country `MX_DARK`, and the receiver is not in the roster: the sender is the mixer, because country is inferred from the sender. Withdrawal. That sender is not stored as a customer.
- Flag set, neither address in the roster, country not `MX_DARK`: deposit, and neither wallet is stored, because the side is unknown.

`XX` stays in `high_risk_countries`. `MX_DARK` was not added to that set. `is_scored_foreign` still treats `MX_DARK` as foreign. With no v6 co-signal that is context only and 0 points.

## Decay

`mixer_window_hours` is 24 and is the full-weight plateau (`mixer_decay_full_hours`). From there the factor falls in a straight line to `mixer_decay_floor` 0.10 at `mixer_decay_end_days` 14, and it stays at 0.10 after that. The reason string and a small score remain. Age is hours since the wallet's latest direct contact at or before the row. The direct row is age 0. Deposit and withdrawal use the same factor.

Measured integer scores at country `CA`, profile `PERSONAL_LIKE`, $2,500: 0h and 24h are 55 and 72; 7 days is 32 and 42; 14 days and 30 days are 6 and 7. The table with factors is in `docs/mixer-touch-fix-2026-11.md`.
