
import os
import time
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from IPython.display import display

from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
    ConfusionMatrixDisplay
)


def evaluate_model(model, dataset, class_names):

    y_true = []
    y_pred = []

    total_inference_time = 0
    total_images = 0

    for images, labels in dataset:

        start_time = time.perf_counter()

        predictions = model(
            images, training=False
        ).numpy()

        end_time = time.perf_counter()

        total_inference_time += end_time - start_time
        total_images += len(images)

        y_true.extend(
            np.argmax(labels.numpy(), axis=1)
        )

        y_pred.extend(
            np.argmax(predictions, axis=1)
        )

    class_ids = list(range(len(class_names)))

    results = {
        "accuracy": accuracy_score(y_true, y_pred),

        "precision": precision_score(
            y_true, y_pred,
            labels=class_ids,
            average="macro",
            zero_division=0
        ),

        "recall": recall_score(
            y_true, y_pred,
            labels=class_ids,
            average="macro",
            zero_division=0
        ),

        "f1_score": f1_score(
            y_true, y_pred,
            labels=class_ids,
            average="macro",
            zero_division=0
        ),

        "parameters": model.count_params(),

        "inference_ms_per_image":
            (total_inference_time / total_images) * 1000
    }

    return results, np.array(y_true), np.array(y_pred)


def show_classification_report(
    y_true, y_pred, class_names
):

    print("CLASSIFICATION REPORT")
    print("=" * 60)

    print(
        classification_report(
            y_true,
            y_pred,
            labels=list(range(len(class_names))),
            target_names=class_names,
            zero_division=0
        )
    )


def plot_confusion_matrix(
    y_true, y_pred, class_names, model_name
):

    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=list(range(len(class_names)))
    )

    fig, ax = plt.subplots(figsize=(10, 8))

    disp = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=class_names
    )

    disp.plot(
        cmap="Blues",
        ax=ax,
        xticks_rotation=45
    )

    plt.title(f"{model_name} - Confusion Matrix")
    plt.tight_layout()
    plt.show()


def save_model_results(
    model_name,
    results,
    training_time,
    model_path,
    output_dir
):

    os.makedirs(output_dir, exist_ok=True)

    model_size_mb = (
        os.path.getsize(model_path) / (1024 ** 2)
    )

    result_row = {
        "model": model_name,
        **results,
        "training_time_seconds": training_time,
        "model_size_mb": model_size_mb
    }

    results_df = pd.DataFrame([result_row])

    csv_path = os.path.join(
        output_dir,
        f"{model_name}_results.csv"
    )

    results_df.to_csv(csv_path, index=False)

    display(results_df)

    print("Results saved to:", csv_path)

    return results_df
