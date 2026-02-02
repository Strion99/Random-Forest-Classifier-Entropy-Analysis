# Random-Forest-Classifier-Entropy-Analysis
Implemented a Random Forest from scratch in Python, manually coding bootstrapping and aggregation logic.  Applied Information Theory (Entropy, Information Gain) to construct trees and analyzed the Bias-Variance Tradeoff to demonstrate variance reduction.


1- Entropy and Decision Trees (Theoretical) 
You are working for a company and the policy is that you must open all emails because
some of them might be from interested customers. You are having many emails daily.
Some of them contain viruses/scams and are classified by your companions which have
opened them (no other way to label). You are the only one having a functioning (not
infected with virus) computer. You have the following information to consider.
You know whether or not emails s1 to s4 (see Table 1) are safe (non-virus), but you do
not know about s5 to s8 (the test set, see Table 2).
• What is the entropy of Virus at the root?
• Which attribute should you choose as the root of a decision tree?
• Build the decision tree to classify as virus or not.
• Classify the test set samples and report the accuracy.

   BodyLength BoldLetters susp.adress Virus
s1: 23          0            Yes      ¬Virus
s2: 18          1            No       ¬Virus
s3: 43          0            Yes      ¬Virus
s4: 68          0            No       Virus
Table 1: Train Set

   BodyLength BoldLetters susp.adress Virus
s5: 20          1          Yes        Virus
s6: 25          1          No         ¬Virus
s7: 60          0          Yes         Virus
s8: 35          0          No          ¬ Virus
Table 2: Test Set

 2- Random Forest (Programming)
Part A 
You will have to implement the Random Forest classifier for continuous data. More
specifically, you will have to implement the following 2 functions:
def TrainRF(X, Y, n trees, min samples leaf)
Inputs:– X: The sample data (samples along rows, features along columns).– Y: The label vector. Y is the class variable you want to predict.– n trees: the number of trees to grow– min samples leaf: minimum number of leaf node observations
Output:– model: This model should contain everything required in order to classify
new samples. It is up to you to decide the structure of the variable. The only
requirement is that it is compatible with your next function.
def PredictRF(model, X)
Inputs:– model: A model previously trained using TrainRF.

– X: A matrix of data to be classified (samples along rows, features along
columns).
Output:– predictions: The vector of predicted classes for each of the input samples.
Rules/Hints: You should use the function sklearn.tree.DecisionTreeClassifier
(see the Documentation for more information) to create the individual trees. Do
not set a random state or else every tree will be the same.
The TrainRF function should use trees with a ’min samples leaf’ statically pro
vided by user. The number of features that shall be considered at each node −
as suggested by the literature − shall be floor(sqrt(nf)), where nf is the total
number of features. Read carefully the DecisionTreeClassifier documentation
as some of the necessary parameters can be calculated internally by using the right
keyword. You can keep the other parameters to their default values.
NOTE: You are not allowed to solve this exercise by using existing implemen
tations of the Random Forest classifier
See Sections 15.1, 15.2 and first paragraph of 15.3 in the book Elements of Statis
tical Learning for more details about Random Forests.
Part B
Test your implementations on the provided dataset: ”Dataset5 XY”. The last
column of the dataset is the categorical label Y (it can only have values 0 or 1);
the rest of the columns are the features X.
More specifically you will need to implement a script which will:– Split the data into a training (70%) and a test sample (30%)– Estimate the accuracies of each individual tree in the forest, and compare
them against the one obtained using the prediction from the Random Forest.
To do so, produce a histogram of the accuracies related to the individual
trees, and indicate with a line or arrow its mean value, and with an other
line/arrow the accuracy obtained with the Random Forest.
How does the discrepancy between the average tree accuracy and the forest accu
racy changes between min samples leaf = 1 and 10, and why?

NOTE: Just for the sake of comparison, you are allowed to compare your results
against an existing Random Forest algorithm to convince us that your code is
doing the right job.
