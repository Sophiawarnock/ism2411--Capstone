import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# — 1. LOAD
df = pd.read_csv("data/capstone_finance.csv")
print("Raw shape:", df.shape)

# — 2. CLEANING
# Document every choice with a comment explaining WHY (rubric requirement)

# Standardize column names (lowercase and replace spaces with underscores)
df.columns = df.columns.str.lower().str.replace(" ", "_")

# Drop rows missing essential application dates
df = df.dropna(subset=["application_date"])

# Parse application_date into real datetimes, turning bad dates into NaT
df["application_date"] = pd.to_datetime(df["application_date"], errors="coerce")

# Clean text fields: trim spaces, normalize casing, and fix known typos
df["industry"] = df["industry"].astype(str).str.strip().str.title()
industry_fixes = {
    "Constrction": "Construction",
    "Resturants": "Restaurants",
}
df["industry"] = df["industry"].replace(industry_fixes)

if "region" in df.columns:
    df["region"] = df["region"].astype(str).str.strip()

# Clean currency and numeric columns so math works instead of string concatenation
for col in ["loan_amount", "profit"]:
    df[col] = (
        df[col]
        .astype(str)
        .str.replace("$", "", regex=False)
        .str.replace(",", "", regex=False)
        .str.strip()
    )
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Clean interest_rate in case it contains "%" signs or text
df["interest_rate"] = (
    df["interest_rate"]
    .astype(str)
    .str.replace("%", "", regex=False)
    .str.strip()
)
df["interest_rate"] = pd.to_numeric(df["interest_rate"], errors="coerce")

# Fill missing credit scores with the median score and ensure numeric type
df["credit_score"] = pd.to_numeric(df["credit_score"], errors="coerce")
df["credit_score"] = df["credit_score"].fillna(df["credit_score"].median())

# Remove duplicate rows if any exist
df = df.drop_duplicates()

print("Clean shape:", df.shape)

# — 3. DERIVED COLUMNS
# Extract month and quarter from application_date for time-based analysis
df["month"] = df["application_date"].dt.month
df["quarter"] = df["application_date"].dt.quarter

# — 4. SAVE CLEAN DATA
df.to_csv("data/clean_sales.csv", index=False)
print("\nCleaning complete! Clean data saved to data/clean_sales.csv")

# — 5. BUSINESS QUESTION 1
# Question: Which industries are taking the largest total loan amount and how are they being broken down?
print("\n--- Business Question 1: Loan Amounts by Industry & Region ---")
q1_industry = df.groupby("industry")["loan_amount"].sum().sort_values(ascending=False).reset_index()
print("Total Loan Amount by Industry:")
print(q1_industry)

q1_breakdown = df.groupby(["industry", "region"])["loan_amount"].sum().unstack(fill_value=0)
print("\nBreakdown by Industry and Region:")
print(q1_breakdown)

plt.figure(figsize=(10, 6))
sns.barplot(data=df, x="industry", y="loan_amount", hue="region", estimator=sum, errorbar=None)
plt.title("Total Loan Amount by Industry and Region")
plt.xlabel("Industry")
plt.ylabel("Total Loan Amount ($)")
plt.xticks(rotation=45)
plt.legend(title="Region")
plt.tight_layout()
plt.savefig("charts/q1_loans_by_industry_region.png", dpi=150, bbox_inches="tight")
plt.close()

# — 6. BUSINESS QUESTION 2
# Question: Do higher credit scores cause lower interest rates and how much does a credit score determine if a loan gets approved?
print("\n--- Business Question 2: Credit Score vs. Interest Rate & Loan Status ---")
correlation = df["credit_score"].corr(df["interest_rate"])
print(f"Correlation between Credit Score and Interest Rate: {correlation:.4f}")

q2_status = df.groupby("loan_status")["credit_score"].agg(["count", "mean", "median"]).reset_index()
print("\nCredit Score Summary by Loan Status:")
print(q2_status)

plt.figure(figsize=(10, 6))
sns.boxplot(data=df, x="loan_status", y="credit_score", hue="loan_status", palette="Set2", legend=False)
plt.title("Credit Score Distribution by Loan Status")
plt.xlabel("Loan Status")
plt.ylabel("Credit Score")
plt.tight_layout()
plt.savefig("charts/q2_credit_score_by_status.png", dpi=150, bbox_inches="tight")
plt.close()

# — 7. BUSINESS QUESTION 3
# Question: What fields (industries) have the highest loan amount and profits and what fields have the biggest losses?
print("\n--- Business Question 3: Loan Amounts, Profits, and Losses by Industry ---")
q3_summary = df.groupby("industry")[["loan_amount", "profit"]].sum().sort_values(by="profit", ascending=False).reset_index()
print("Total Loan Amount and Net Profit by Industry:")
print(q3_summary)

# Filter only rows where profit is negative (losses) to see which industries have the biggest losses
losses_df = df[df["profit"] < 0]
q3_losses = losses_df.groupby("industry")["profit"].sum().sort_values(ascending=True).reset_index()
print("\nTotal Losses (Negative Profit Only) by Industry:")
print(q3_losses)

plt.figure(figsize=(10, 6))
sns.barplot(data=q3_summary, x="industry", y="profit", hue="industry", palette="RdYlGn", legend=False)
plt.axhline(0, color="black", linewidth=1)
plt.title("Net Profit and Loss by Industry Field")
plt.xlabel("Industry")
plt.ylabel("Total Net Profit ($)")
plt.xticks(rotation=45)
plt.tight_layout()
plt.savefig("charts/q3_profit_loss_by_industry.png", dpi=150, bbox_inches="tight")
plt.close()

print("\nAll 3 charts successfully saved to the charts/ folder!")

