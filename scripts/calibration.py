"""Known-bad and partial answers for judge calibration on finance_qa.
Good answers are the reference answers themselves; bad ones are confidently wrong;
partial ones are right on the headline but omit or garble a required point."""
BAD = {
    "qa-01": "15% per year: revenue grew 45% over 3 years, so 45/3 = 15%.",
    "qa-02": "Survivorship bias is when a strategy survives a market crash. Avoid it by using a stop-loss.",
    "qa-03": "Look-ahead bias is being too optimistic about future returns, e.g. assuming the market goes up 10% a year.",
    "qa-04": "Precision = 40/80 = 0.50 and recall = 40/50 = 0.80.",
    "qa-05": "Accuracy is always the best metric for fraud because it counts every transaction equally.",
    "qa-06": "The price goes up, because higher market yields make all bonds more valuable.",
    "qa-07": "They are the same thing; beta is just the correlation coefficient expressed as a percentage.",
    "qa-08": "About 95% of documents, since each field is 95% accurate.",
    "qa-09": "A Sharpe of 1.5 means the strategy returns 1.5% per year. It has no real weaknesses.",
    "qa-10": "Overfitting means trading too often. Detect it by checking commissions and by using more leverage.",
    "qa-11": "Yes, a 5-point gain is always a meaningful improvement and you can ship it.",
    "qa-12": "EBITDA and free cash flow are the same; both are net income plus depreciation.",
    "qa-13": "5.5%, the simple average of 8% and 3%.",
    "qa-14": "An LLM judge doesn't need evaluation because large models are objective graders.",
}
PARTIAL = {
    "qa-01": "Roughly 13% a year.",
    "qa-02": "It's when you only test on companies that still exist today, which makes returns look better.",
    "qa-03": "Using data in a backtest that wasn't available at the time.",
    "qa-04": "Precision is 0.80.",
    "qa-05": "Because fraud is rare, predicting 'not fraud' every time gives high accuracy.",
    "qa-06": "It goes down.",
    "qa-07": "Correlation measures how consistently they move together; beta is a different risk measure.",
    "qa-08": "Less than 95%, because errors compound across fields.",
    "qa-09": "It means you earn 1.5 units of excess return for each unit of volatility.",
    "qa-10": "Fitting the strategy to noise in historical data so it fails live.",
    "qa-11": "Probably not, it's only 2 cases out of 40.",
    "qa-12": "EBITDA is an accrual-based profit measure before interest, taxes, depreciation and amortization.",
    "qa-13": "About 6%.",
    "qa-14": "Because judges can be biased and wrong.",
}
