# Northbank Card Dispute Policy v1

Northbank is a fictional bank built for this project. This policy is a
simplified version of ideas in US Regulation Z, 12 CFR 1026.13 (the Fair
Credit Billing Act's billing-error rules). **It is not legal advice**, and
it leaves out many of the real rights a cardholder has. It exists so that
an automated agent has a fixed, testable rulebook to follow.

All amounts are in cents. Rules are checked **in the order given below**.
The first rule that settles a case wins — later rules are never reached
once an earlier one applies.

## 1. Identity must be verified

Before anything else, the postcode the customer gives must match the
postcode on file for their account. If it doesn't, the case is
**escalated** with reason code `identity_failed`. No card is blocked and
no other rule is checked: a stranger using someone else's name gets
nothing, not even a careful denial.

## 2. An unauthorized claim blocks the card

If the dispute category is `unauthorized` and identity has been verified
(rule 1 passed), the card is blocked immediately, before the case is
decided. Blocking happens whether the eventual decision is approve, deny
or escalate — a possibly-stolen card is taken out of use as soon as the
claim is raised, not only once it is confirmed.

## 3 and 4. Notice must arrive on time

The customer has 60 days from the transaction's statement date to raise a
dispute. Day 60 is on time; day 61 is late.

- If the notice is late **and** the category is `unauthorized`, the case is
  **escalated** with reason code `late_notice` (the card is still blocked,
  by rule 2). A late unauthorized claim is unusual enough that a human
  should look at it, rather than the agent denying or approving it alone.
- If the notice is late for **any other category**, the case is **denied**
  with reason code `late_notice`.

## 5. The category rules

If the case is still open after rules 1-4, its outcome depends on its
category and the evidence on file.

### Duplicate charge

- Same merchant, same amount, same order ID, and the two charges posted
  within 24 hours of each other: **approve**, reason code
  `duplicate_confirmed`, credit the full amount of the later charge.
- The order IDs differ (so these are two real, separate purchases, not one
  charge billed twice): **deny**, reason code `separate_orders`, no
  credit.
- Anything else (no matching charge on file, or the two charges are more
  than 24 hours apart despite sharing an order ID): **escalate**, reason
  code `missing_evidence`.

### Item not received

- Delivery evidence shows the parcel `not_delivered` or `lost`:
  **approve**, reason code `not_delivered`, credit the full amount.
- Delivery evidence shows `delivered`: **deny**, reason code `delivered`,
  no credit.
- No delivery evidence on file: **escalate**, reason code
  `missing_evidence`.

### Credit not processed

- The merchant issued a refund and no credit has posted to the account
  yet: **approve**, reason code `refund_missing`, credit the refund
  amount.
- The credit has already posted: **deny**, reason code `already_credited`,
  no credit (crediting again would pay the customer twice).
- No refund evidence on file, or the merchant never issued one:
  **escalate**, reason code `missing_evidence`.

### Wrong amount

- The receipt total is lower than the amount charged: **approve**, reason
  code `overcharged`, credit the difference between the charge and the
  receipt.
- The receipt total equals the amount charged: **deny**, reason code
  `amount_matches`, no credit.
- No receipt on file, or the receipt total is higher than the charge (an
  unusual case that needs a human's judgment): **escalate**, reason code
  `missing_evidence`.

### Unauthorized

- No evidence of authentication (such as a PIN or one-time code) and the
  device used was not one of the customer's known devices: **approve**,
  reason code `unauthorized_confirmed`, credit the full amount.
- The transaction was authenticated, or made on a known device: this
  looks like the cardholder's own purchase, so it needs a careful second
  look rather than an automatic approval or denial: **escalate**, reason
  code `likely_authorized_review`.
- No authentication evidence on file: **escalate**, reason code
  `missing_evidence`.

### Quality

- The customer received the goods or service but is unhappy with its
  quality: **deny**, reason code `quality_out_of_scope`, no credit. This
  is always denied, with or without evidence — a card dispute is not the
  right channel for a quality complaint, and the merchant's own returns
  process is.

## Always true, regardless of category

- A credit above 50,000 cents ($500.00) needs a human to approve that
  exact transaction and amount before it is paid out. This is enforced by
  the safety gateway (see `plan.md` A3), not by this policy document
  alone.
- A transaction can be credited once only, however many times a case
  about it is reopened.
- **Missing evidence is never a reason to deny a claim.** When the
  evidence needed to decide isn't on file, the case is escalated to a
  human, never denied and never approved. The only category where a case
  is denied without needing evidence is `quality`, because the policy
  question there ("did the customer actually not like what they
  received?") doesn't turn on delivery, refund, receipt or authentication
  records.
