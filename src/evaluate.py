import numpy as np

# accuracy = np.mean(y_pred == y_val)
# correct / all preductions
def accuracy(y_true, y_pred):
    return np.mean(y_true == y_pred)

# average of accuracy on each individual class
def balanced_accuracy(y_true, y_pred):
    
    # Identify distinct classes, 0 1 2
    classes = np.unique(y_true)
    recalls = []

    # Calculate accuracy within each class
    # Suppose y_true = np.array([1, 0, 2, 1, 1, 0])
    for cls in classes:
        # True whenever y_true == current class
        mask = y_true == cls # same length as y_true
        recall = np.mean(y_pred[mask] == y_true[mask])
        recalls.append(recall)

    # Return the mean of class accuracies
    # recalls = [score on interior, score on ext, score on aerial]
    return np.mean(recalls)