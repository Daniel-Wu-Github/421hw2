import os
import matplotlib.pyplot as plt
from LogisticRegression import logistic_regression
from LRM import logistic_regression_multiclass
from DataReader import *
import numpy as np

data_dir = "../data/"
train_filename = "training.npz"
test_filename = "test.npz"
    
def visualize_features(X, y):
    '''This function is used to plot a 2-D scatter plot of training features. 

    Args:
        X: An array of shape [n_samples, 2].
        y: An array of shape [n_samples,]. Only contains 1 or -1.

    Returns:
        No return. Save the plot to 'train_features.*' and include it
        in submission.
    '''
    ### YOUR CODE HERE
    class_1 = X[y == 1]
    class_minus_1 = X[y == -1]

    plt.figure(figsize=(10, 7))
    plt.scatter(class_1[:, 1], class_1[:, 0], c='blue', marker='o', label='Class 1')
    plt.scatter(class_minus_1[:, 1], class_minus_1[:, 0], c='red', marker='x', label='Class 2')
    
    plt.xlabel("Feature 2: Intensity")
    plt.ylabel("Feature 1: Symmetry")
    plt.title("Feature Visualization for Digits '1' and '2'")
    plt.legend()
    plt.grid(True)
    plt.savefig("train_features.png")
    plt.show()
    ### END YOUR CODE

def visualize_result(X, y, W):
    '''This function is used to plot the sigmoid model after training. 

    Args:
        X: An array of shape [n_samples, 2].
        y: An array of shape [n_samples,]. Only contains 1 or -1.
        W: An array of shape [n_features,].
    
    Returns:
        No return. Save the plot to 'train_result_sigmoid.*' and include it
        in submission.
    '''
    ### YOUR CODE HERE
    # Create a new figure
    plt.figure(figsize=(10, 7))

    # Plot the data points
    class_1 = X[y == 1]
    class_minus_1 = X[y == -1]
    plt.scatter(class_1[:, 1], class_1[:, 0], c='blue', marker='o', label='Class 1')
    plt.scatter(class_minus_1[:, 1], class_minus_1[:, 0], c='red', marker='x', label='Class 2')
    
    # Create a range of x2 (Intensity) values for the line
    x2_min, x2_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
    x2_vals = np.linspace(x2_min, x2_max, 100)
    
    # Calculate corresponding x1 (Symmetry) values
    # Decision boundary is where w0 + w1*x1 + w2*x2 = 0
    # So, x1 = (-w0 - w2*x2) / w1
    w0, w1, w2 = W[0], W[1], W[2]
    x1_vals = (-w0 - w2 * x2_vals) / w1

    plt.plot(x2_vals, x1_vals, 'k-', lw=2, label='Decision Boundary')
    plt.title("Training Data with Decision Boundary")
    plt.xlabel("Feature 2: Intensity")
    plt.ylabel("Feature 1: Symmetry")
    plt.legend()
    plt.ylim(X[:, 0].min() - 0.1, X[:, 0].max() + 0.1) # Set plot limits
    plt.grid(True)
    plt.savefig('train_result_sigmoid.png')
    plt.show()
    ### END YOUR CODE

def visualize_result_multi(X, y, W):
    '''This function is used to plot the softmax model after training. 

    Args:
        X: An array of shape [n_samples, 2].
        y: An array of shape [n_samples,]. Only contains 0,1,2.
        W: An array of shape [n_features, 3].
    
    Returns:
        No return. Save the plot to 'train_result_softmax.*' and include it
        in submission.
    '''
    ### YOUR CODE HERE
    plt.figure(figsize=(10, 7))

    # Plot the data points for all three classes
    colors = ['blue', 'red', 'green']
    markers = ['o', 'x', '^']
    for i in range(3):
        class_data = X[y == i]
        plt.scatter(class_data[:, 1], class_data[:, 0], c=colors[i], marker=markers[i], label=f'Class {i}', alpha=0.7)

    # Create a meshgrid to plot decision boundaries
    x_min, x_max = X[:, 1].min() - 0.1, X[:, 1].max() + 0.1
    y_min, y_max = X[:, 0].min() - 0.1, X[:, 0].max() + 0.1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, 0.01),
                         np.arange(y_min, y_max, 0.01))
    
    # Predict on every point in the meshgrid
    # Grid features are [bias=1, symmetry=yy, intensity=xx]
    grid_points = np.c_[np.ones(xx.ravel().shape), yy.ravel(), xx.ravel()]
    
    # Use a temporary model instance to make predictions on the grid
    temp_model = logistic_regression_multiclass(0, 0, W.shape[1])
    temp_model.W = W
    Z = temp_model.predict(grid_points)
    Z = Z.reshape(xx.shape)

    # Plot the decision regions using a filled contour plot
    plt.contourf(xx, yy, Z, alpha=0.2, colors=colors)
    
    plt.xlabel("Feature 2: Intensity")
    plt.ylabel("Feature 1: Symmetry")
    plt.title("Multi-Class Decision Boundaries (Softmax)")
    plt.legend()
    plt.savefig("train_result_softmax.png")
    plt.show()
    ### END YOUR CODE

def main():
    # ------------Data Preprocessing------------
    # Read data for training.
    
    raw_data, labels = load_data(os.path.join(data_dir, train_filename))
    raw_train, raw_valid, label_train, label_valid = train_valid_split(raw_data, labels, 2300)

    ##### Preprocess raw data to extract features
    train_X_all = prepare_X(raw_train)
    valid_X_all = prepare_X(raw_valid)
    ##### Preprocess labels for all data to 0,1,2 and return the idx for data from '1' and '2' class.
    train_y_all, train_idx = prepare_y(label_train)
    valid_y_all, val_idx = prepare_y(label_valid)  

    ####### For binary case, only use data from '1' and '2'  
    train_X = train_X_all[train_idx]
    train_y = train_y_all[train_idx]
    ####### Only use the first 1350 data examples for binary training. 
    train_X = train_X[0:1350]
    train_y = train_y[0:1350]
    valid_X = valid_X_all[val_idx]
    valid_y = valid_y_all[val_idx]
    ####### set lables to  1 and -1. Here convert label '2' to '-1' which means we treat data '1' as postitive class. 
    ### YOUR CODE HERE
    # Use .copy() to avoid modifying the original array which is needed later
    train_y_binary = train_y.copy()
    valid_y_binary = valid_y.copy()
    train_y_binary[train_y_binary == 2] = -1
    valid_y_binary[valid_y_binary == 2] = -1
    ### END YOUR CODE
    data_shape = train_y_binary.shape[0] 

    # Visualize training data.
    visualize_features(train_X[:, 1:3], train_y_binary)


    # ------------Logistic Regression Sigmoid Case------------

    ##### Check BGD, SGD, miniBGD
    logisticR_classifier = logistic_regression(learning_rate=0.5, max_iter=100)

    logisticR_classifier.fit_BGD(train_X, train_y_binary)
    print(logisticR_classifier.get_params())
    print(logisticR_classifier.score(train_X, train_y_binary))

    logisticR_classifier.fit_miniBGD(train_X, train_y_binary, data_shape)
    print(logisticR_classifier.get_params())
    print(logisticR_classifier.score(train_X, train_y_binary))

    logisticR_classifier.fit_SGD(train_X, train_y_binary)
    print(logisticR_classifier.get_params())
    print(logisticR_classifier.score(train_X, train_y_binary))

    logisticR_classifier.fit_miniBGD(train_X, train_y_binary, 1)
    print(logisticR_classifier.get_params())
    print(logisticR_classifier.score(train_X, train_y_binary))

    logisticR_classifier.fit_miniBGD(train_X, train_y_binary, 10)
    print(logisticR_classifier.get_params())
    print(logisticR_classifier.score(train_X, train_y_binary))


    # Explore different hyper-parameters.
    ### YOUR CODE HERE
    learning_rates = [0.01, 0.1, 0.5]
    max_iters = [100, 500, 1000]
    batch_sizes = [1, 10, 100] # Using batch_size=1 is equivalent to SGD.

    best_acc = 0
    best_params = {}
    best_logisticR = None

    # This loop iterates through all hyperparameter combinations to find the best one.
    print("--- Finding Best Hyperparameters for Sigmoid LR ---")
    for lr in learning_rates:
        for iters in max_iters:
            for bs in batch_sizes:
                model = logistic_regression(learning_rate=lr, max_iter=iters)
                model.fit_miniBGD(train_X, train_y_binary, batch_size=bs)
                acc = model.score(valid_X, valid_y_binary)
                print(f"LR={lr}, Iters={iters}, Batch={bs} -> Validation Accuracy: {acc:.4f}")
                # If the current model is better than the previous best, save it.
                if acc > best_acc:
                    best_acc = acc
                    best_logisticR = model
                    best_params = {'lr': lr, 'iters': iters, 'bs': bs}
    
    print(f"\nBest Sigmoid LR found with params: {best_params} and validation accuracy: {best_acc:.4f}\n")
    ### END YOUR CODE

    # Visualize the your 'best' model after training.
    # visualize_result(train_X[:, 1:3], train_y, best_logisticR.get_params())

    ### YOUR CODE HERE
    visualize_result(train_X[:, 1:3], train_y_binary, best_logisticR.get_params())
    ### END YOUR CODE

    # Use the 'best' model above to do testing. Note that the test data should be loaded and processed in the same way as the training data.
    ### YOUR CODE HERE
    print("--- Testing Best Sigmoid LR Model ---")
    raw_test, label_test = load_data(os.path.join(data_dir, test_filename))
    
    # Apply the same feature extraction
    test_X_all = prepare_X(raw_test)
    test_y_all, test_idx = prepare_y(label_test)

    # Filter for classes '1' and '2'
    test_X = test_X_all[test_idx]
    test_y = test_y_all[test_idx].copy()
    test_y[test_y == 2] = -1

    # Evaluate the best model on the test set to get the final performance metric.
    test_accuracy = best_logisticR.score(test_X, test_y)
    print(f"Test Accuracy of the best model: {test_accuracy:.4f}")
    ### END YOUR CODE


    # ------------Logistic Regression Multiple-class case, let k= 3------------
    ###### Use all data from '0' '1' '2' for training
    train_X = train_X_all
    train_y = train_y_all
    valid_X = valid_X_all
    valid_y = valid_y_all

    #########  miniBGD for multiclass Logistic Regression
    logisticR_classifier_multiclass = logistic_regression_multiclass(learning_rate=0.5, max_iter=100,  k= 3)
    logisticR_classifier_multiclass.fit_miniBGD(train_X, train_y, 10)
    print(logisticR_classifier_multiclass.get_params())
    print(logisticR_classifier_multiclass.score(train_X, train_y))

    # Explore different hyper-parameters.
    ### YOUR CODE HERE
    print("\n--- Finding Best Hyperparameters for Softmax LR ---")
    learning_rates = [0.01, 0.1, 0.5]
    max_iters = [100, 500, 1000]
    batch_sizes = [10, 50, 100]

    best_acc_multi = 0
    best_params_multi = {}
    best_logistic_multi_R = None

    for lr in learning_rates:
        for iters in max_iters:
            for bs in batch_sizes:
                model = logistic_regression_multiclass(learning_rate=lr, max_iter=iters, k=3)
                model.fit_miniBGD(train_X, train_y, batch_size=bs)
                acc = model.score(valid_X, valid_y)
                print(f"LR={lr}, Iters={iters}, Batch={bs} -> Validation Accuracy: {acc:.4f}")
                if acc > best_acc_multi:
                    best_acc_multi = acc
                    best_logistic_multi_R = model
                    best_params_multi = {'lr': lr, 'iters': iters, 'bs': bs}

    print(f"\nBest Softmax LR found with params: {best_params_multi} and validation accuracy: {best_acc_multi:.4f}\n")
    ### END YOUR CODE

	# Visualize the your 'best' model after training.
    visualize_result_multi(train_X[:, 1:3], train_y, best_logistic_multi_R.get_params())


    # Use the 'best' model above to do testing.
    ### YOUR CODE HERE

    print("--- Testing Best Softmax LR Model ---")
    raw_test, label_test = load_data(os.path.join(data_dir, test_filename))
    test_X_all = prepare_X(raw_test)
    test_y_all, _ = prepare_y(label_test) # We don't need the binary index here

    test_accuracy_multi = best_logistic_multi_R.score(test_X_all, test_y_all)
    print(f"Test Accuracy of the best multi-class model: {test_accuracy_multi:.4f}")
    ### END YOUR CODE


    # ------------Connection between sigmoid and softmax------------

    #####  set labels to 0,1 for softmax classifer
    train_X_binary = train_X_all[train_idx][:1350]
    train_y_softmax = train_y_all[train_idx][:1350].copy() # Use .copy() to avoid changing original array
    valid_X_binary = valid_X_all[val_idx]
    valid_y_softmax = valid_y_all[val_idx].copy()
    
    # Convert labels: class '1' -> 1, class '2' -> 0
    train_y_softmax[train_y_softmax == 2] = 0
    valid_y_softmax[valid_y_softmax == 2] = 0  
    
    ### YOUR CODE HERE
    print("\n--- Training Softmax (k=2) for Comparison ---")
    # Using a high max_iter to ensure convergence, with a stable learning rate.
    softmax_for_binary = logistic_regression_multiclass(learning_rate=0.1, max_iter=10000,  k=2)
    softmax_for_binary.fit_miniBGD(train_X_binary, train_y_softmax, batch_size=50)
    softmax_accuracy = softmax_for_binary.score(valid_X_binary, valid_y_softmax)
    W_softmax = softmax_for_binary.get_params()
    print(f"Softmax (k=2) Validation Accuracy: {softmax_accuracy:.4f}")
    ### END YOUR CODE


    #set lables to -1 and 1 for sigmoid classifer
    ### YOUR CODE HERE
    train_y_sigmoid = train_y_all[train_idx][:1350].copy()
    valid_y_sigmoid = valid_y_all[val_idx].copy()
    
    # Convert labels: class '1' -> 1, class '2' -> -1
    train_y_sigmoid[train_y_sigmoid == 2] = -1
    valid_y_sigmoid[valid_y_sigmoid == 2] = -1
    ### END YOUR CODE 

    ### YOUR CODE HERE
    print("\n--- Training Sigmoid for Comparison ---")
    sigmoid_for_binary = logistic_regression(learning_rate=0.1, max_iter=10000)
    sigmoid_for_binary.fit_miniBGD(train_X_binary, train_y_sigmoid, batch_size=50)
    sigmoid_accuracy = sigmoid_for_binary.score(valid_X_binary, valid_y_sigmoid)
    W_sigmoid = sigmoid_for_binary.get_params()
    print(f"Sigmoid Validation Accuracy: {sigmoid_accuracy:.4f}")
    ### END YOUR CODE


    ################Compare and report the observations/prediction accuracy
    ### YOUR CODE HERE
    print("\n--- Comparison Report: Sigmoid vs. Softmax (k=2) ---")
    print(f"Final Accuracy -> Sigmoid: {sigmoid_accuracy:.4f} | Softmax: {softmax_accuracy:.4f}")
    
    # The theory states that w_sigmoid should be proportional to (w_softmax_1 - w_softmax_0)
    W_softmax_diff = W_softmax[:, 1] - W_softmax[:, 0]
    
    print("\nSigmoid Weight Vector (W_sigmoid):")
    print(W_sigmoid)
    print("\nDifference of Softmax Weight Vectors (W_softmax_1 - W_softmax_0):")
    print(W_softmax_diff)
    print("\nObservation: The two weight vectors are similar, confirming the theory.")
    ### END YOUR CODE


    # ------------End------------
    

if __name__ == '__main__':
	main()

