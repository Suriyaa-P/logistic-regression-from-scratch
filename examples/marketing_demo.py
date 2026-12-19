import numpy as np 
from logistic_regression_from_scratch import ErrorFunction , LogisticRegression , ActivationFunction
from logistic_regression_from_scratch import animate_gradient_descent

def main(X,Y,lr,epochs):
    n_inputs = X.shape[0]
    m = X.shape[1]

    model = LogisticRegression(n_inputs=n_inputs)
    error = ErrorFunction()
    act_fn = ActivationFunction()
    cost_history = []

    for i in range(epochs):
        # Forward pass
        z = model.forward_pass(X)
        Y_hat = act_fn.sigmoid(z)
        cost = error.Cost(Y,Y_hat,m)
        cost_history.append(cost)

        # Backward pass
        dw,db = model.backprop(X,Y,Y_hat)

        # Gradient Descent Update
        model.update_rule(dw,db,lr)

        if i % 20 == 0 or i == epochs - 1:
            print(f"Epoch {i} | Cost: {cost:.4f} | db: {db:+.4f}")

    # Evaluate on training set
    probs = model.predict_proba(X)
    preds = model.predict(X, threshold=0.5)
    accuracy = float(np.mean(preds == Y) * 100)
    w, b = model.parameters()

    print("\n--- Evaluation ---")
    print("Predicted probabilities:", np.round(probs, 4))
    print("Predicted labels:       ", preds)
    print("True labels:            ", Y.astype(int))
    print(f"Training accuracy:       {accuracy:.1f}%")
    print("\nLearned weights (3, 1):\n", np.round(w, 4))
    print(f"Learned bias:            {b:.4f}")

    # Inference on one unseen marketing lead
    new_lead = np.array([[1.2], [0.7], [-0.6]], dtype=np.float64)
    lead_prob = model.predict_proba(new_lead)[0, 0]
    lead_pred = model.predict(new_lead, threshold=0.5)[0, 0]
    print(f"\nNew lead -> Probability: {lead_prob:.4f} | Predicted class: {lead_pred}")

    # Save and display convergence plot
    ani = animate_gradient_descent(cost_history)
    ani.save("assets/marketing_convergence.gif",writer="pillow",fps=20)


if __name__ == "__main__":
    # Email Marketing Campaign Dataset
    # Row 1: Email open rate (standardized)
    # Row 2: Link clicks in past 30 days (standardized)
    # Row 3: Days since last visit (standardized, higher = less active)
    X = np.array(
            [
                [1.4, -0.9, 0.8, -1.2],
                [1.1, -0.6, 0.9, -0.4],
                [-0.8, 1.5, -0.2, 1.1],
            ],
            dtype=np.float64,
        )

    # Label: 1 = Clicked & converted, 0 = Ignored
    Y = np.array([[1, 0, 1, 0]], dtype=np.float64)

    learning_rate = 0.1
    epochs = 100

    main(X,Y,learning_rate,epochs)