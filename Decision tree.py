#!/usr/bin/env python
# coding: utf-8

# ### Import Libraries

# In[59]:


import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.tree import export_text
from sklearn.feature_selection import mutual_info_classif
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.tree import DecisionTreeClassifier, plot_tree

# ### LOAD DATASET

# In[60]:


df = pd.read_csv('Titanic-Dataset.csv')

# In[61]:


print('Shape:', df.shape)

# In[62]:


print(df.head())

# ### BASIC CHECKS & PREPROCESSING

# In[63]:


print( df.isnull().sum())

# In[64]:


print( df.duplicated().sum())

# In[65]:


df = df.drop(columns=['PassengerId', 'Name', 'Ticket', 'Cabin'], errors='ignore')

# In[66]:


df['Age'] = df['Age'].fillna(df['Age'].median())

# In[67]:


df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

# In[68]:


label_enc = LabelEncoder()
df['Sex'] = label_enc.fit_transform(df['Sex'])
df['Embarked'] = label_enc.fit_transform(df['Embarked'])

# #### DECLARE FEATURE VECTOR & TARGET VARIABLE

# In[69]:


X = df.drop('Survived', axis=1)
y = df['Survived']

# #### FEATURE SELECTION(Information Gain via Mutual Information)

# In[70]:


mi_scores = mutual_info_classif(X, y, random_state=42)
mi_df = pd.DataFrame({'Feature': X.columns, 'Mutual Information Score': mi_scores})
mi_df = mi_df.sort_values(by='Mutual Information Score', ascending=False)

print('\n--- Attribute Selection Measure: Information Gain Ranking ---')
print(mi_df)

# In[71]:


cols_to_drop = mi_df[mi_df['Mutual Information Score'] == 0][
    'Feature'
].tolist()
X = X.drop(columns=cols_to_drop)
print(f'Dropped zero-score columns: {cols_to_drop}')

# #### TRAIN-TEST SPLIT

# In[72]:


X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.33, random_state=42, stratify=y
)

print('\nTraining set shape:', X_train.shape)
print('Test set shape:', X_test.shape)

# #### DECISION TREE CLASSIFIER FROM SCRATCH

# 

# In[73]:


class Node:

  def __init__(
      self,
      feature=None,
      threshold=None,
      left=None,
      right=None,
      *,
      value=None
  ):
    self.feature = feature  # Index of feature to split on
    self.threshold = threshold  # Threshold value for split
    self.left = left  # Left child node
    self.right = right  # Right child node
    self.value = value  # Predicted class if leaf node

  @property
  def is_leaf(self):
    return self.value is not None


class ScratchDecisionTree:

  def __init__(self, min_samples_split=2, max_depth=100):
    self.min_samples_split = min_samples_split
    self.max_depth = max_depth
    self.root = None

  def fit(self, X, y):
    self.root = self._grow_tree(X, y)

  def _grow_tree(self, X, y, depth=0):
    n_samples, n_features = X.shape
    n_labels = len(np.unique(y))

    # Stopping criteria
    if (
        depth >= self.max_depth
        or n_labels == 1
        or n_samples < self.min_samples_split
    ):
      leaf_value = self._most_common_label(y)
      return Node(value=leaf_value)

    # Find the best split
    best_feat, best_thresh = self._best_split(X, y, n_features)

    if best_feat is None:
      leaf_value = self._most_common_label(y)
      return Node(value=leaf_value)

    # Split children
    left_idxs, right_idxs = self._split(X[:, best_feat], best_thresh)
    left = self._grow_tree(X[left_idxs, :], y[left_idxs], depth + 1)
    right = self._grow_tree(X[right_idxs, :], y[right_idxs], depth + 1)
    return Node(
        feature=best_feat, threshold=best_thresh, left=left, right=right
    )

  def _best_split(self, X, y, n_features):
    best_gain = -1
    split_idx, split_thresh = None, None

    for feat_idx in range(n_features):
      X_column = X[:, feat_idx]
      thresholds = np.unique(X_column)

      for thr in thresholds:
        gain = self._information_gain(y, X_column, thr)

        if gain > best_gain:
          best_gain = gain
          split_idx = feat_idx
          split_thresh = thr

    return split_idx, split_thresh

  def _information_gain(self, y, X_column, threshold):
    # Parent gini impurity
    parent_gini = self._gini(y)

    # Create split
    left_idxs, right_idxs = self._split(X_column, threshold)
    if len(left_idxs) == 0 or len(right_idxs) == 0:
      return 0
s
    # Calculate weighted Gini impurity of children
    n = len(y)
    n_l, n_r = len(left_idxs), len(right_idxs)
    gini_l, gini_r = self._gini(y[left_idxs]), self._gini(y[right_idxs])
    child_gini = (n_l / n) * gini_l + (n_r / n) * gini_r

    # Information Gain is reduction in impurity
    return parent_gini - child_gini

  def _gini(self, y):
    proportions = [np.count_nonzero(y == c) / len(y) for c in np.unique(y)]
    return 1.0 - sum(p**2 for p in proportions)

  def _split(self, X_column, split_thresh):
    left_idxs = np.argwhere(X_column <= split_thresh).flatten()
    right_idxs = np.argwhere(X_column > split_thresh).flatten()
    return left_idxs, right_idxs

  def _most_common_label(self, y):
    return np.bincount(y).argmax()

  def predict(self, X):
    return np.array([self._traverse_tree(x, self.root) for x in X])

  def _traverse_tree(self, x, node):
    if node.is_leaf:
      return node.value

    if x[node.feature] <= node.threshold:
      return self._traverse_tree(x, node.left)
    return self._traverse_tree(x, node.right)


# Train the scratch model using dataframe values
scratch_tree = ScratchDecisionTree(max_depth=4)
scratch_tree.fit(X_train.values, y_train.values)

y_pred_scratch = scratch_tree.predict(X_test.values)
print(
    '\nModel Accuracy Score (Scratch Decision Tree):',
    round(accuracy_score(y_test, y_pred_scratch), 4),
)

# #### EVALUATION

# In[74]:


print(classification_report(y_test, y_pred_scratch))

plt.figure(figsize=(6, 5))
cm = confusion_matrix(y_test, y_pred_scratch)
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.title('Confusion Matrix - Scratch Decision Tree')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# #### TEXT-BASED TREE RULES & PLOT

# In[75]:


clf_en = DecisionTreeClassifier(criterion='entropy', max_depth=4, random_state=0)
clf_en.fit(X_train, y_train)

# In[76]:


tree_rules = export_text(clf_en, feature_names=list(X.columns))
print('\n--- Decision Tree Text Rules ---')
print(tree_rules)

# #### Flowchart

# In[77]:


plt.figure(figsize=(18, 10), dpi=300)
plot_tree(
    clf_en,
    feature_names=X.columns,
    class_names=['Not Survived', 'Survived'],
    filled=True,
    rounded=True,
    fontsize=10,
)
plt.title(
    'Optimized Decision Tree Flowchart (Titanic Dataset)',
    fontsize=16,
    fontweight='bold',
)
plt.tight_layout()
plt.show()

# In[ ]:




# In[ ]:



