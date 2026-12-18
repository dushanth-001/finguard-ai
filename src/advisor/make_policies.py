import os
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer

POLICIES = {
    "credit_utilization_policy": [
        "Credit Utilization Policy",
        "Applicants whose credit card utilization is above 80 percent are treated as high risk.",
        "Utilization between 30 and 50 percent is considered healthy and is preferred.",
        "To improve utilization, applicants should pay down card balances and avoid new card spending for 3 months before reapplying.",
        "Requesting a credit limit increase can also lower utilization, provided spending stays the same.",
    ],
    "late_payment_policy": [
        "Late Payment Policy",
        "Any payment 90 or more days late is a major negative factor and may lead to rejection.",
        "Payments 30 to 59 days late are a moderate negative factor.",
        "Applicants must show 6 consecutive months of on-time payments before reapplying after a rejection caused by late payments.",
        "Setting up auto-debit for EMIs and card bills is strongly recommended.",
    ],
    "debt_and_income_policy": [
        "Debt and Income Policy",
        "The debt-to-income ratio should ideally be below 0.40. Ratios above 0.60 usually lead to rejection.",
        "Applicants can lower their ratio by closing small loans early or consolidating debts into a single lower-interest loan.",
        "Applicants may add a co-applicant with stable income to improve eligibility.",
        "A stable monthly income with salary slips for the last 6 months strengthens the application.",
    ],
    "reapplication_policy": [
        "Reapplication Policy",
        "A rejected applicant may reapply after 90 days.",
        "Before reapplying, the applicant should address the top rejection reasons shared in the decision explanation.",
        "Applicants can request a smaller loan amount or a longer tenure, which lowers the monthly EMI burden.",
        "Financial counselling is available free of charge at all branches.",
    ],
}

os.makedirs("data/policies", exist_ok=True)
styles = getSampleStyleSheet()
for name, lines in POLICIES.items():
    doc = SimpleDocTemplate(f"data/policies/{name}.pdf", pagesize=A4)
    story = [Paragraph(lines[0], styles["Title"]), Spacer(1, 12)]
    for line in lines[1:]:
        story += [Paragraph(line, styles["BodyText"]), Spacer(1, 8)]
    doc.build(story)

print("Policy PDFs created in data/policies/")