"""Search, dynamic programming and irregular linear algebra."""

# Author entry, comparison function, input type, (absolute, relative) tolerances, reference parameters.
CASES = {
    "greedy_nms": ("greedy_nms", "greedy_nms", "float32", (0., 0.), {}),
    "roi_align_center_sample": ("roi_align_center_sample", "roi_align_center_sample", "float32", (.0001, 0.), {}),
    "radix2_fft": ("radix2_fft", "radix2_fft", "float32", ((.0003, 0.),) * 2, {}),
    "nested_jagged_mean_pool": ("nested_jagged_mean_pool", "nested_jagged_mean_pool",
                                "float32", ((2.e-5, 0.),) * 2, {}),
    "nested_jagged_mean_pool_identity": ("nested_jagged_mean_pool_indexed", "nested_jagged_mean_pool_indexed",
                                         "float32", ((2.e-5, 0.),) * 2, {}),
    "nested_jagged_mean_pool_split": ("nested_jagged_mean_pool_split", "nested_jagged_mean_pool",
                                      "float32", ((2.e-5, 0.),) * 2, {}),
    "kmeans_assign": ("kmeans_assign", "kmeans_assign", "float16", [[0.0, 0.0], [0.0002, 0.0]], {}),
    "sorted_nucleus_cutoff": ("sorted_nucleus_cutoff", "nucleus", "float32", [[0.0002, 0.0], [0.0, 0.0]], {}),
    "insertion_top_k": ("topk_rows", "insertion_top_k", "float32", [[0.0, 0.0], [0.0, 0.0]], {}),
    "viterbi": ("viterbi_decode", "viterbi", "float32", [[0.0, 0.0], [2e-05, 0.0]], {}),
    "smith_waterman": ("smith_waterman_score", "smith_waterman", "int32", [0.0, 0.0], {}),
    "bitonic_sort": ("bitonic_sort_rows", "bitonic_sort", "float32", [0.0, 0.0], {}),
    "mla_head_query_projection": ("head_projection", "mla_head_projection", "float16", [0.03, 0.0], {}),
    "mla_head_value_projection": ("head_projection", "mla_head_projection", "float16", [0.03, 0.0], {}),
    "csr_spmm": ("csr_spmm", "csr_spmm", "int32", [3e-05, 0.0], {}),
}
