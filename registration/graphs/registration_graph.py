from langgraph.graph import StateGraph, START, END

from registration.state import RegistrationState

from registration.nodes.input_discovery import input_discovery_node
from registration.nodes.muzzle_cropping import muzzle_cropping_node
from registration.nodes.image_quality import image_quality_node
from registration.nodes.normalization import normalization_node
from registration.nodes.biometric_quality import biometric_quality_node
from registration.nodes.dataset_merge import dataset_merge_node

from registration.nodes.embedding_training import (
    embedding_training_node,
    embedding_training_skipped_node,
    should_train_embedding,
)

from registration.nodes.svm_training import (
    svm_training_node,
)

def build_registration_graph():

    graph = StateGraph(RegistrationState)

    graph.add_node(
        "input_discovery",
        input_discovery_node,
    )

    graph.add_node(
        "muzzle_cropping",
        muzzle_cropping_node,
    )

    graph.add_node(
        "image_quality",
        image_quality_node,
    )

    graph.add_node(
        "normalization",
        normalization_node,
    )

    graph.add_node(
        "biometric_quality",
        biometric_quality_node,
    )

    graph.add_node(
        "dataset_merge",
        dataset_merge_node,
    )

    graph.add_node(
        "embedding_training",
        embedding_training_node,
    )

    graph.add_node(
        "embedding_training_skipped",
        embedding_training_skipped_node,
    )

    graph.add_node(
        "svm_training",
        svm_training_node,
    )

    graph.add_edge(START, "input_discovery")

    graph.add_edge(
        "input_discovery",
        "muzzle_cropping",
    )

    graph.add_edge(
        "muzzle_cropping",
        "image_quality",
    )

    graph.add_edge(
        "image_quality",
        "normalization",
    )

    graph.add_edge(
        "normalization",
        "biometric_quality",
    )

    graph.add_edge(
        "biometric_quality",
        "dataset_merge",
    )

    # Decide whether embedding training should run.
    graph.add_conditional_edges(
        "dataset_merge",
        should_train_embedding,
        {
            "train": "embedding_training",
            "skip": "embedding_training_skipped",
        },
    )

    graph.add_edge(
        "embedding_training",
        "svm_training",
    )

    graph.add_edge(
        "embedding_training_skipped",
        "svm_training",
    )

    graph.add_edge(
        "svm_training",
        END,
    )
    return graph.compile()