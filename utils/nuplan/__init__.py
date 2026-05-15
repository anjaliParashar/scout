# utils/__init__.py
"""
Convenience re-exports so scripts can write:
    from utils import HeteroBNNEmbedding, train_bnn, ...
"""

from utils.nuplan.data_utils import (
    EMBEDDING_COLS,
    DEFAULT_PARQUET,
    set_seed,
    load_parquet,
    build_concatenated_embedding,
    load_and_prepare,
)
from utils.nuplan.tsne_utils import (
    run_tsne,
    get_or_compute_tsne,
    choose_vis_indices,
)
from utils.nuplan.mi_utils import (
    build_cluster_info,
    compute_mi_batch,
    fit_support_and_compute_mi,
)
from utils.nuplan.bnn_utils import (
    HeteroBNNEmbedding,
    train_bnn,
    mc_predict,
    batched_posterior_draws,
)
from utils.nuplan.cv_utils import (
    control_variates_estimator,
    compute_local_cv_parallel,
)
from utils.nuplan.al_utils import (
    minmax01,
    lambda_schedule,
    select_batch,
    compute_hooks,
    add_common_args,
)
from utils.nuplan.plot_utils import (
    plot_continuous,
    plot_categorical,
    plot_acquisition,
    plot_cumulative_selection,
)
