# Business Problem

## Problem
Bank gives loans. Some customers do not repay (default). Each default
causes a direct money loss. Manual checking is slow and inconsistent.

## Goal
Predict whether a customer will default within 2 years, explain why,
and guide rejected customers on how to improve.

## Users
- Loan officer: sees decision + reasons
- Applicant: gets advice from the chatbot
- Risk team: monitors model health (drift)

## Cost logic
- Approving a customer who defaults (False Negative) = loses the full loan
- Rejecting a good customer (False Positive) = loses only the interest profit
- So missing a defaulter is MUCH costlier than a wrong rejection

## Success metrics
- Primary: ROC-AUC, PR-AUC (data is imbalanced, accuracy is misleading)
- Secondary: Recall on defaulters at an acceptable precision
- Business: expected cost saved vs approving everyone

## Data
Kaggle "Give Me Some Credit": 150,000 customers, 10 features,
target = SeriousDlqin2yrs (1 = default)