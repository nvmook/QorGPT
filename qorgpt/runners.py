"""Validation for Kaggle/Colab accelerator and resume routing."""


def validate_selection(platform, accelerator, tpu_model, previous_platform, session,
                       has_resume_bundle=False):
    if platform not in ("kaggle", "colab"):
        raise ValueError("platform must be kaggle or colab")
    if accelerator not in ("gpu", "tpu"):
        raise ValueError("accelerator must be gpu or tpu")
    if tpu_model not in ("v5e-8", "v5e-1"):
        raise ValueError("tpu_model must be v5e-8 or v5e-1")
    if previous_platform not in ("kaggle", "colab"):
        raise ValueError("previous_platform must be kaggle or colab")
    if int(session) < 1:
        raise ValueError("session must be >= 1")
    if platform == "kaggle" and accelerator == "tpu" and tpu_model != "v5e-8":
        raise ValueError("Kaggle TPU selection must be v5e-8")
    # For Colab GPU (T4) the tpu_model field is ignored.
    if platform == "colab" and accelerator == "tpu" and tpu_model != "v5e-1":
        raise ValueError("Colab TPU selection must be v5e-1")
    if int(session) > 1 and previous_platform == "colab" and not has_resume_bundle:
        raise ValueError("previous_platform=colab requires the previous GitHub Actions resume artifact")
    return True
