from pathlib import Path

import pandas as pd

main_file_name = "SMSSpamCollection.tsv"
path_to_local_dir = Path(__file__).resolve().parent
data_file_path = path_to_local_dir / main_file_name

df = pd.read_csv(data_file_path, sep="\t", header=None, names=["Label", "Text"])

"""
ham     4825
spam     747
Name: count, dtype: int64
"""


def create_balanced_dataset(df):
    # Count the instances of "spam"
    num_spam = df[df["Label"] == "spam"].shape[0]

    # Randomly sample "ham" instances to match the number of "spam" instances
    ham_subset = df[df["Label"] == "ham"].sample(num_spam, random_state=42)

    # Combine ham "subset" with "spam"
    balanced_df = pd.concat([ham_subset, df[df["Label"] == "spam"]])

    return balanced_df


balanced_df = create_balanced_dataset(df)
"""
ham     747
spam    747
Name: count, dtype: int64
"""

# Next, we change the string class labels "ham" and "spam" into integer class labels 0 and 1:
balanced_df["Label"] = balanced_df["Label"].map({"ham": 0, "spam": 1})
"""
      Label  Text
3714      0  If i not meeting ü all rite then i'll go home ...
1311      0  I.ll always be there, even if its just in spir...
548       0                   Sorry that took so long, omw now
1324      0  I thk 50 shd be ok he said plus minus 10.. Did...
3184      0  Dunno i juz askin cos i got a card got 20% off...
...     ...                                                ...
5547      1  Had your contract mobile 11 Mnths? Latest Moto...
5566      1  REMINDER FROM O2: To get 2.50 pounds free call...
5567      1  This is the 2nd time we have tried 2 contact u...
"""


# Let's now define a function that randomly splits the balanced dataset into training, validation, and test sets:
def random_split(
    df: pd.DataFrame, train_frac: float, validation_frac: float
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    # Shuffle the entire DataFrame
    df = df.sample(frac=1, random_state=42).reset_index(drop=True)

    # Calculate split indices
    train_end = int(len(df) * train_frac)
    validation_end = train_end + int(len(df) * validation_frac)

    # Split the DataFrame
    train_df = df[:train_end]
    validation_df = df[train_end:validation_end]
    test_df = df[validation_end:]

    return train_df, validation_df, test_df


train_df, validation_df, test_df = random_split(balanced_df, 0.7, 0.1)

train_df.to_csv(path_to_local_dir / "train.csv", index=None)
validation_df.to_csv(path_to_local_dir / "validation.csv", index=None)
test_df.to_csv(path_to_local_dir / "test.csv", index=None)
