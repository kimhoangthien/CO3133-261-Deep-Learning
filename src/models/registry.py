from .a1.linear import LinearClassifier
from .a1.mlp import MLP
from .a1.cnn import CNNClassifier
from .a1.rnn import RNNClassifier
from .a1.transformer import TransformerClassifier


def build_linear(config, metadata):
    return LinearClassifier(
        metadata["input_shape"],
        metadata["num_classes"],
        **config["model"].get("parameters", {}),
    )


def build_mlp(config, metadata):
    parameters = config["model"].get("parameters", {})
    return MLP(
        input_shape=metadata["input_shape"],
        hidden_size=parameters.get("hidden_size", 256),
        num_classes=metadata["num_classes"],
    )


def build_cnn(config, metadata):
    parameters = config["model"].get("parameters", {})
    return CNNClassifier(
        input_shape=metadata["input_shape"],
        num_classes=metadata["num_classes"],
        base_channels=parameters.get("base_channels", 32),
        fc_size=parameters.get("fc_size", 128),
        dropout_rate=parameters.get("dropout_rate", 0.5),
    )


def build_rnn(config, metadata):
    return RNNClassifier(
        input_shape=metadata["input_shape"],
        num_classes=metadata["num_classes"],
        **config["model"].get("parameters", {}),
    )


def build_transformer(config, metadata):
    return TransformerClassifier(
        metadata["input_shape"],
        metadata["num_classes"],
        **config["model"].get("parameters", {}),
    )


def build_a2_cnn(config, metadata):
    from .a2.simple_cnn import SimpleCNN
    return SimpleCNN(metadata["input_shape"][0], metadata["num_classes"],
                     **config["model"].get("parameters", {}))


def build_a2_resnet(config, metadata):
    from .a2.resnet18 import ResNet18Classifier
    return ResNet18Classifier(metadata["num_classes"], **config["model"].get("parameters", {}))


def build_a3(config, metadata):
    from .a3.image_encoder import ImageEncoder
    from .a3.text_encoder import TextEncoder
    from .a3.multimodal_classifier import MultimodalClassifier
    p = config["model"].get("parameters", {})
    mode = config["model"]["name"]
    image_dim, text_dim = p.get("image_dim", 256), p.get("text_dim", 256)
    image = None if mode == "text_only" else ImageEncoder(
        image_dim, p.get("image_pretrained", True), p.get("freeze_image", False))
    text = None if mode == "image_only" else TextEncoder(
        text_dim, p.get("text_model", "distilbert/distilbert-base-uncased"),
        p.get("freeze_text", False))
    return MultimodalClassifier(mode, metadata["num_classes"], image_dim, text_dim,
                                p.get("fusion_dim", 256), image, text)


# TODO(A23-INTEGRATION): Coordinate model registry changes across member branches.
MODELS = {
    ("a2", "simple_cnn"): build_a2_cnn,
    ("a2", "resnet18"): build_a2_resnet,
    **{("a3", name): build_a3 for name in ("image_only", "text_only", "concat", "gated")},
    ("a1", "linear"): build_linear,
    ("a1", "mlp"): build_mlp,
    ("a1", "cnn"): build_cnn,
    ("a1", "rnn"): build_rnn,
    ("a1", "transformer"): build_transformer,
}


def build_model(config, metadata):
    key = (config["assignment"], config["model"]["name"])
    if key not in MODELS:
        raise NotImplementedError(f"Model {key} is not implemented.")
    return MODELS[key](config, metadata)
