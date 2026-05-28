# =========================================================
# PROJECT 1 - ASSOCIATION RULE MINING
# BUSINESS TYPE: GROCERY STORE
# MODULE USED: PANDAS ONLY
# =========================================================

import pandas as pd

# =========================================================
# STEP 1 - LOAD CSV FILE
# =========================================================
# CSV FORMAT:
# Transaction_ID,Items
#
# Example:
# T001,"Bread,Milk,Eggs"
# T002,"Rice,Coffee,Sugar"
#
# Replace grocery_dataset.csv with your file name
# =========================================================

df = pd.read_csv("Grocery_Transactions.csv")

print("\n================ ORIGINAL DATA ================\n")
print(df)

# =========================================================
# STEP 2 - DATA CLEANING / PREPROCESSING
# =========================================================

# Remove duplicate rows
df = df.drop_duplicates()

# Remove incomplete records
df = df.dropna()

# Standardize column names
df.columns = ["Transaction_ID", "Items"]

# Convert items to lowercase and remove spaces
df["Items"] = df["Items"].str.lower()

# =========================================================
# STEP 3 - CONVERT ITEMS INTO LIST
# =========================================================

transactions = []

for items in df["Items"]:
    item_list = items.split(",")

    cleaned_items = []

    for item in item_list:
        cleaned_item = item.strip()

        if cleaned_item != "":
            cleaned_items.append(cleaned_item)

    # Remove duplicate items inside transaction
    cleaned_items = list(set(cleaned_items))

    transactions.append(cleaned_items)

print("\n================ CLEANED TRANSACTIONS ================\n")
for t in transactions[:5]:
    print(t)

# =========================================================
# STEP 4 - GET ALL UNIQUE ITEMS
# =========================================================

all_items = []

for transaction in transactions:
    for item in transaction:
        if item not in all_items:
            all_items.append(item)

print("\n================ UNIQUE ITEMS ================\n")
print(all_items)

# =========================================================
# STEP 5 - CREATE ONE-HOT ENCODED TABLE
# =========================================================

encoded_data = []

for transaction in transactions:

    row = {}

    for item in all_items:

        if item in transaction:
            row[item] = 1
        else:
            row[item] = 0

    encoded_data.append(row)

encoded_df = pd.DataFrame(encoded_data)

print("\n================ ONE HOT ENCODED DATA ================\n")
print(encoded_df.head())

# =========================================================
# STEP 6 - MINIMUM SUPPORT THRESHOLD
# =========================================================

min_support = 0.20
transaction_count = len(transactions)

print("\nTotal Transactions:", transaction_count)
print("Minimum Support Threshold:", min_support)

# =========================================================
# STEP 7 - FREQUENT 1-ITEMSETS
# =========================================================

frequent_itemsets = []

for item in all_items:

    support_count = encoded_df[item].sum()
    support = support_count / transaction_count

    if support >= min_support:

        frequent_itemsets.append({
            "Itemset": item,
            "Support_Count": support_count,
            "Support": round(support, 2)
        })

frequent_df = pd.DataFrame(frequent_itemsets)

print("\n================ FREQUENT 1-ITEMSETS ================\n")
print(frequent_df)

# =========================================================
# STEP 8 - FREQUENT 2-ITEMSETS
# =========================================================

pair_results = []

for i in range(len(all_items)):

    for j in range(i + 1, len(all_items)):

        item1 = all_items[i]
        item2 = all_items[j]

        count = 0

        for transaction in transactions:

            if item1 in transaction and item2 in transaction:
                count += 1

        support = count / transaction_count

        if support >= min_support:

            pair_results.append({
                "Itemset": item1 + " & " + item2,
                "Support_Count": count,
                "Support": round(support, 2)
            })

pair_df = pd.DataFrame(pair_results)

print("\n================ FREQUENT 2-ITEMSETS ================\n")
print(pair_df)

# =========================================================
# STEP 9 - ASSOCIATION RULES
# =========================================================

rules = []

for i in range(len(all_items)):

    for j in range(len(all_items)):

        if i != j:

            item_a = all_items[i]
            item_b = all_items[j]

            count_a = 0
            count_ab = 0

            for transaction in transactions:

                if item_a in transaction:
                    count_a += 1

                if item_a in transaction and item_b in transaction:
                    count_ab += 1

            if count_a > 0:

                confidence = count_ab / count_a
                support = count_ab / transaction_count

                # Lift Formula
                count_b = 0

                for transaction in transactions:
                    if item_b in transaction:
                        count_b += 1

                support_b = count_b / transaction_count

                if support_b > 0:
                    lift = confidence / support_b
                else:
                    lift = 0

                if support >= min_support:

                    rules.append({
                        "Rule": item_a + " -> " + item_b,
                        "Support": round(support, 2),
                        "Confidence": round(confidence, 2),
                        "Lift": round(lift, 2)
                    })

rules_df = pd.DataFrame(rules)

print("\n================ ASSOCIATION RULES ================\n")
print(rules_df)

# =========================================================
# STEP 10 - CORRELATION ANALYSIS
# =========================================================

print("\n================ ITEM CORRELATION MATRIX ================\n")

correlation_matrix = encoded_df.corr()

print(correlation_matrix)

# =========================================================
# STEP 11 - SIMPLE TEXT-BASED CHARTS
# =========================================================
# Since ONLY pandas is allowed,
# we will create text charts instead of matplotlib graphs.
# =========================================================

print("\n================ SUPPORT CHART ================\n")

for index, row in frequent_df.iterrows():

    bars = "*" * int(row["Support"] * 50)

    print(
        row["Itemset"],
        "|",
        bars,
        "(" + str(row["Support"]) + ")"
    )

# =========================================================
# STEP 12 - RECOMMENDATIONS
# =========================================================

print("\n================ RECOMMENDATIONS ================\n")

if len(rules_df) > 0:

    sorted_rules = rules_df.sort_values(
        by="Confidence",
        ascending=False
    )

    top_rules = sorted_rules.head(5)

    for index, row in top_rules.iterrows():

        print(
            "Customers who buy",
            row["Rule"].split(" -> ")[0],
            "also tend to buy",
            row["Rule"].split(" -> ")[1]
        )

else:

    print("No strong association rules found.")

# =========================================================
# STEP 13 - SAVE OUTPUTS TO CSV FILES
# =========================================================

frequent_df.to_csv("frequent_1_itemsets.csv", index=False)
pair_df.to_csv("frequent_2_itemsets.csv", index=False)
rules_df.to_csv("association_rules.csv", index=False)
correlation_matrix.to_csv("correlation_matrix.csv")

print("\n================ FILES SAVED ================\n")

print("frequent_1_itemsets.csv")
print("frequent_2_itemsets.csv")
print("association_rules.csv")
print("correlation_matrix.csv")

print("\nPROJECT COMPLETED SUCCESSFULLY.")