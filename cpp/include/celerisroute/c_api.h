/* Flat C ABI of the celerisroute native core.
 *
 * A stable, dependency-free entry point for languages that call C (Julia's
 * ccall, Rust, C#, ...). It exposes what the nanobind module exposes to
 * Python and nothing that changes solver behaviour.
 *
 * Conventions
 *   - Every symbol starts with cr_. Objects are opaque handles.
 *   - Functions return an int32_t status: CR_OK (0) or one of the CR_ERR_*
 *     codes. The message of the last error on the calling thread is returned
 *     by cr_last_error(). No C++ exception ever crosses this boundary.
 *   - Indices (vertices, edges, rows, vessels) are 0-based.
 *   - Sparse matrices are passed in compressed sparse column form
 *     (colptr[ncols + 1], rowval[nnz], nzval[nnz]), 0-based.
 *   - Results are owned by result handles. Accessors return pointers into
 *     the handle; they stay valid until the handle is freed. Pointers into a
 *     network (edge arrays, topological order, ...) stay valid until the
 *     network is freed.
 *   - *_free functions accept NULL and never fail.
 *   - Native worker threads never call back into the caller.
 *
 * Threads: a network is immutable and may be shared. Calls on one engine,
 * and calls that change or price one fleet, are serialised internally;
 * cr_fleet_cancel may be called from any thread at any time.
 */
#ifndef CELERISROUTE_C_API_H
#define CELERISROUTE_C_API_H

#include <stddef.h>
#include <stdint.h>

#if defined(_WIN32)
#if defined(CELERISROUTE_C_BUILD)
#define CR_API __declspec(dllexport)
#else
#define CR_API __declspec(dllimport)
#endif
#else
#define CR_API __attribute__((visibility("default")))
#endif

#ifdef __cplusplus
extern "C" {
#endif

/* Version of this ABI. Changes whenever a signature or struct layout
 * changes; callers must refuse a library with a different value. */
#define CR_ABI_VERSION 1

/* ------------------------------------------------------------------ codes */

enum {
    CR_OK = 0,
    CR_ERR_INVALID_ARGUMENT = 1, /* bad input: shapes, ids, values */
    CR_ERR_CYCLE = 2,            /* the network has a directed cycle */
    CR_ERR_CONFIGURATION = 3,    /* infeasible configuration, e.g. oneTBB requested but absent */
    CR_ERR_NOT_IMPLEMENTED = 4,  /* e.g. max_paths > 1 with rcsp, a non-cumulative resource */
    CR_ERR_INTERNAL = 5,         /* any other failure, including out of memory */
};

enum { CR_ALGORITHM_DAG = 0, CR_ALGORITHM_RCSP = 1, CR_ALGORITHM_AUTO = 2 };

enum {
    CR_STATUS_OPTIMAL = 0,
    CR_STATUS_UNREACHABLE = 1,
    CR_STATUS_INFEASIBLE = 2,
    CR_STATUS_INTERRUPTED = 3,
};

enum { CR_SCHEDULER_THREADS = 0, CR_SCHEDULER_TBB = 1, CR_SCHEDULER_AUTO = 2 };
enum { CR_PARTITIONER_AUTO = 0, CR_PARTITIONER_SIMPLE = 1, CR_PARTITIONER_STATIC = 2 };
enum { CR_SENSE_CUMULATIVE = 0 };

/* ---------------------------------------------------------------- structs */

/* Counters of one solve. Label fields are zero for the DAG algorithm. */
typedef struct cr_solve_stats {
    double solve_seconds;
    uint64_t labels_created;
    uint64_t labels_extended;
    uint64_t labels_dominated;
    uint64_t labels_infeasible;
    uint64_t max_active_labels;
    uint64_t pareto_labels;
} cr_solve_stats;

/* Vessels for cr_fleet_add_vessels. Per-vessel lists are in compressed row
 * form: vessel i owns entries [ptr[i], ptr[i + 1]) of the matching arrays,
 * and every ptr array has count + 1 entries. Mirrors
 * celerisroute::FleetVessels. */
typedef struct cr_fleet_vessels {
    size_t count;
    const int64_t* source;     /* count */
    const int64_t* target;     /* count */
    const double* fixed_cost;  /* count */
    const double* limits;      /* count x tracked resources, row-major; NULL: the graph's */
    size_t limits_len;
    const int64_t* fixed_ptr;  /* route-level master coefficients */
    const int64_t* fixed_row;
    const double* fixed_value;
    size_t fixed_len;
    const int64_t* offset_ptr; /* edge-cost offsets; +inf forbids the edge */
    const int64_t* offset_edge;
    const double* offset_value;
    size_t offset_len;
    const int64_t* coef_ptr;   /* vessel-specific coefficients as (edge, row, value) */
    const int64_t* coef_edge;
    const int64_t* coef_row;
    const double* coef_value;
    size_t coef_len;
} cr_fleet_vessels;

/* Bytes held by a fleet, by owner. */
typedef struct cr_fleet_memory {
    uint64_t shared_graph;
    uint64_t shared_pricing;
    uint64_t vessels;
    uint64_t bound_cache;
    uint64_t workspaces;
    uint64_t results;
} cr_fleet_memory;

/* Scalar fields of a fleet result. */
typedef struct cr_fleet_result_info {
    double update_seconds;
    double solve_seconds;
    double assemble_seconds;
    uint64_t num_failed;
    uint64_t num_interrupted;
    uint32_t threads;
    int32_t cancelled;
    int32_t timed_out;
    int32_t reserved;
    cr_solve_stats labels;
} cr_fleet_result_info;

/* Options of cr_fleet_price_vessel. */
typedef struct cr_vessel_price_options {
    double tolerance;
    double time_limit; /* seconds; +inf for none */
    uint32_t max_paths;
    int32_t negative_only;
    int32_t exclude_fixed;
    int32_t reserved;
} cr_vessel_price_options;

/* ---------------------------------------------------------------- handles */

typedef struct cr_builder cr_builder;
typedef struct cr_network cr_network;
typedef struct cr_engine cr_engine;
typedef struct cr_fleet cr_fleet;
typedef struct cr_solution cr_solution;
typedef struct cr_pricing_result cr_pricing_result;
typedef struct cr_fleet_result cr_fleet_result;
typedef struct cr_vessel_result cr_vessel_result;

/* ---------------------------------------------------------------- library */

CR_API int32_t cr_abi_version(void);
CR_API const char* cr_core_version(void);
CR_API int32_t cr_tbb_available(void);
CR_API const char* cr_tbb_version(void); /* "" without oneTBB */
/* Message of the last failed call on this thread ("" if none). */
CR_API const char* cr_last_error(void);
CR_API uint32_t cr_hardware_threads(void);

/* ---------------------------------------------------------------- builder */

CR_API int32_t cr_builder_create(uint64_t num_vertices, cr_builder** out);
CR_API void cr_builder_free(cr_builder* builder);
CR_API int32_t cr_builder_num_vertices(const cr_builder* builder, uint32_t* out);
CR_API int32_t cr_builder_num_edges(const cr_builder* builder, uint32_t* out);
/* Declares a resource. sense must be CR_SENSE_CUMULATIVE. */
CR_API int32_t cr_builder_add_resource(cr_builder* builder, const char* name, double lower,
                                       double upper, double initial, int32_t sense);
CR_API int32_t cr_builder_num_resources(const cr_builder* builder, size_t* out);
/* Appends `count` edges; resources are given as `num_resources` columns of
 * `count` values each, by name. Either every edge is added or none. */
CR_API int32_t cr_builder_add_edges(cr_builder* builder, size_t count, const int64_t* source,
                                    const int64_t* target, const double* cost,
                                    size_t num_resources, const char* const* names,
                                    const double* const* columns, uint32_t* out_first);
/* Number of resource names used by edges, declared or not, and each name. */
CR_API int32_t cr_builder_num_resource_names(const cr_builder* builder, size_t* out);
CR_API int32_t cr_builder_resource_name(const cr_builder* builder, size_t index,
                                        const char** out);
/* Freezes the edges and the declared resources into a network. Fails when
 * an edge uses an undeclared resource. */
CR_API int32_t cr_builder_compile(const cr_builder* builder, cr_network** out);

/* ---------------------------------------------------------------- network */

CR_API void cr_network_free(cr_network* network);
CR_API int32_t cr_network_num_vertices(const cr_network* network, uint32_t* out);
CR_API int32_t cr_network_num_edges(const cr_network* network, uint32_t* out);
CR_API int32_t cr_network_is_acyclic(const cr_network* network, int32_t* out);
/* One directed cycle v0 -> ... -> vk -> v0; empty when acyclic. */
CR_API int32_t cr_network_cycle(const cr_network* network, const uint32_t** data, size_t* len);
/* Empty when cyclic. */
CR_API int32_t cr_network_topological_order(const cr_network* network, const uint32_t** data,
                                             size_t* len);
CR_API int32_t cr_network_edge_source(const cr_network* network, const uint32_t** data,
                                      size_t* len);
CR_API int32_t cr_network_edge_target(const cr_network* network, const uint32_t** data,
                                      size_t* len);
CR_API int32_t cr_network_edge_cost(const cr_network* network, const double** data, size_t* len);
/* Resource columns: every name used by an edge or declared. */
CR_API int32_t cr_network_num_resources(const cr_network* network, size_t* out);
CR_API int32_t cr_network_resource_info(const cr_network* network, size_t column,
                                        const char** name, double* lower, double* upper,
                                        double* initial, int32_t* declared, int32_t* tracked);
CR_API int32_t cr_network_resource_column(const cr_network* network, const char* name,
                                          size_t* out);
CR_API int32_t cr_network_edge_resource(const cr_network* network, size_t column,
                                        const double** data, size_t* len);
CR_API int32_t cr_network_with_costs(const cr_network* network, const double* cost, size_t len,
                                     cr_network** out);
/* Resolves CR_ALGORITHM_AUTO and checks `unconstrained` like every solve. */
CR_API int32_t cr_network_resolve_algorithm(const cr_network* network, int32_t algorithm,
                                            int32_t unconstrained, int32_t* out);
/* Shortest path(s). max_paths > 1 returns the K cheapest distinct paths and
 * requires the DAG algorithm. */
CR_API int32_t cr_network_solve(const cr_network* network, uint32_t source, uint32_t target,
                                int32_t algorithm, int32_t unconstrained,
                                double dominance_tolerance, uint32_t max_paths,
                                cr_solution** out);

/* --------------------------------------------------------------- solution */

CR_API void cr_solution_free(cr_solution* solution);
/* Number of paths; at least 1 (a single non-optimal entry when none exists). */
CR_API int32_t cr_solution_count(const cr_solution* solution, size_t* out);
CR_API int32_t cr_solution_status(const cr_solution* solution, size_t index, int32_t* out);
CR_API int32_t cr_solution_cost(const cr_solution* solution, size_t index, double* out);
CR_API int32_t cr_solution_edges(const cr_solution* solution, size_t index,
                                 const uint32_t** data, size_t* len);
/* Final value per resource column; empty when no path was found. */
CR_API int32_t cr_solution_resources(const cr_solution* solution, size_t index,
                                     const double** data, size_t* len);
CR_API int32_t cr_solution_stats(const cr_solution* solution, size_t index, cr_solve_stats* out);

/* ---------------------------------------------------------- pricing engine */

/* The dual matrix A is num_rows x num_edges in CSC form; colptr may be NULL
 * when nnz == 0. */
CR_API int32_t cr_engine_create(const cr_network* network, uint32_t source, uint32_t target,
                                int32_t algorithm, int32_t unconstrained, size_t num_rows,
                                size_t ncols, const int64_t* colptr, const int64_t* rowval,
                                const double* nzval, size_t nnz, double fixed_cost,
                                const int64_t* fixed_index, const double* fixed_value,
                                size_t fixed_len, double dominance_tolerance, cr_engine** out);
CR_API void cr_engine_free(cr_engine* engine);
CR_API int32_t cr_engine_info(const cr_engine* engine, int32_t* algorithm,
                              size_t* num_constraints, int32_t* target_reachable,
                              uint32_t* active_vertices, uint32_t* active_edges);
/* cost - A' duals for every edge of the network, written to out[num_edges]. */
CR_API int32_t cr_engine_reduced_costs(const cr_engine* engine, const double* duals, size_t len,
                                       double* out, size_t out_len);
CR_API int32_t cr_engine_solve(cr_engine* engine, const double* duals, size_t len,
                               uint32_t max_paths, int32_t negative_only, double tolerance,
                               cr_pricing_result** out);
/* Solves engines[0..count) on up to `threads` native threads (0: one per
 * hardware thread). duals[i] has dual_len[i] entries; num_duals is 1 (shared
 * by all engines) or count. out[i] always receives a result handle; a
 * failed engine's handle carries its message in cr_pricing_result_error. */
CR_API int32_t cr_solve_batch(cr_engine* const* engines, size_t count,
                              const double* const* duals, const size_t* dual_len,
                              size_t num_duals, uint32_t max_paths, int32_t negative_only,
                              double tolerance, uint32_t threads, cr_pricing_result** out);

CR_API void cr_pricing_result_free(cr_pricing_result* result);
/* "" when the engine succeeded. */
CR_API int32_t cr_pricing_result_error(const cr_pricing_result* result, const char** out);
CR_API int32_t cr_pricing_result_status(const cr_pricing_result* result, int32_t* out);
CR_API int32_t cr_pricing_result_best_reduced_cost(const cr_pricing_result* result, double* out);
CR_API int32_t cr_pricing_result_num_columns(const cr_pricing_result* result, size_t* out);
CR_API int32_t cr_pricing_result_column(const cr_pricing_result* result, size_t index,
                                        const uint32_t** edges, size_t* num_edges,
                                        double* original_cost, double* reduced_cost,
                                        const double** resources, size_t* num_resources,
                                        const int64_t** coef_row, const double** coef_value,
                                        size_t* num_coefs);
CR_API int32_t cr_pricing_result_stats(const cr_pricing_result* result, double* update_seconds,
                                       double* solve_seconds, double* reconstruct_seconds,
                                       cr_solve_stats* labels);

/* ------------------------------------------------------------------ fleet */

/* Shared coefficients either as a CSC matrix (width == 0; colptr has
 * num_edges + 1 entries, or is NULL for an empty matrix), or as `width`
 * (row, value) pairs per edge (width > 0; row and value have
 * num_edges * width entries, a negative row marks an unused pair). */
CR_API int32_t cr_fleet_create(const cr_network* network, int32_t algorithm,
                               int32_t unconstrained, size_t num_rows, const int64_t* colptr,
                               const int64_t* rowval, const double* nzval, size_t nnz,
                               size_t width, const int64_t* row, const double* value,
                               size_t indexed_len, int32_t scheduler, int32_t partitioner,
                               uint32_t threads, int32_t per_vessel_update,
                               double dominance_tolerance, uint64_t bound_cache_bytes,
                               cr_fleet** out);
CR_API void cr_fleet_free(cr_fleet* fleet);
CR_API int32_t cr_fleet_add_vessels(cr_fleet* fleet, const cr_fleet_vessels* vessels,
                                    size_t* out_first);
CR_API int32_t cr_fleet_prepare(cr_fleet* fleet);
CR_API int32_t cr_fleet_update_duals(cr_fleet* fleet, const double* duals, size_t len);
/* time_limit in seconds; +inf for none, 0 interrupts every vessel. */
CR_API int32_t cr_fleet_solve(cr_fleet* fleet, uint32_t max_paths, int32_t negative_only,
                              double tolerance, double time_limit, cr_fleet_result** out);
CR_API int32_t cr_fleet_price(cr_fleet* fleet, const double* duals, size_t len,
                              uint32_t max_paths, int32_t negative_only, double tolerance,
                              double time_limit, cr_fleet_result** out);
/* Never blocks; safe from any thread. */
CR_API int32_t cr_fleet_cancel(cr_fleet* fleet);
CR_API int32_t cr_fleet_num_vessels(const cr_fleet* fleet, size_t* out);
CR_API int32_t cr_fleet_num_constraints(const cr_fleet* fleet, size_t* out);
CR_API int32_t cr_fleet_threads(const cr_fleet* fleet, uint32_t* out);
CR_API int32_t cr_fleet_algorithm(const cr_fleet* fleet, int32_t* out);
CR_API int32_t cr_fleet_scheduler(const cr_fleet* fleet, int32_t* out);
CR_API int32_t cr_fleet_prepared(const cr_fleet* fleet, int32_t* out);
CR_API int32_t cr_fleet_has_duals(const cr_fleet* fleet, int32_t* out);
/* Prepares the fleet; writes one flag per vessel to out[len]. */
CR_API int32_t cr_fleet_reachable(cr_fleet* fleet, uint8_t* out, size_t len);
CR_API int32_t cr_fleet_memory_get(const cr_fleet* fleet, cr_fleet_memory* out);
/* Test hook: the vessel fails on every solve; a negative index switches it off. */
CR_API int32_t cr_fleet_debug_fail_vessel(cr_fleet* fleet, int64_t vessel);

/* Prices one vessel on the calling thread with caller-supplied reduced
 * costs, one per edge (see PricingFleet::price_vessel). */
CR_API int32_t cr_fleet_price_vessel(cr_fleet* fleet, size_t vessel,
                                     const double* edge_reduced_costs, size_t len,
                                     const int64_t* forbidden, size_t forbidden_len,
                                     const cr_vessel_price_options* options,
                                     cr_vessel_result** out);

/* ----------------------------------------------------------- fleet result */

CR_API void cr_fleet_result_free(cr_fleet_result* result);
CR_API int32_t cr_fleet_result_info_get(const cr_fleet_result* result,
                                        cr_fleet_result_info* out);
/* Per vessel. */
CR_API int32_t cr_fleet_result_status(const cr_fleet_result* result, const int8_t** data,
                                      size_t* len);
CR_API int32_t cr_fleet_result_best_reduced_cost(const cr_fleet_result* result,
                                                 const double** data, size_t* len);
CR_API int32_t cr_fleet_result_vessel_seconds(const cr_fleet_result* result,
                                              const double** data, size_t* len);
CR_API int32_t cr_fleet_result_column_ptr(const cr_fleet_result* result, const int64_t** data,
                                          size_t* len);
/* "" where the vessel did not fail. */
CR_API int32_t cr_fleet_result_error(const cr_fleet_result* result, size_t vessel,
                                     const char** out);
/* Per column. */
CR_API int32_t cr_fleet_result_column_vessel(const cr_fleet_result* result,
                                             const int64_t** data, size_t* len);
CR_API int32_t cr_fleet_result_original_cost(const cr_fleet_result* result,
                                             const double** data, size_t* len);
CR_API int32_t cr_fleet_result_reduced_cost(const cr_fleet_result* result, const double** data,
                                            size_t* len);
/* columns x resource columns, row-major. */
CR_API int32_t cr_fleet_result_resources(const cr_fleet_result* result, const double** data,
                                         size_t* len);
CR_API int32_t cr_fleet_result_edge_ptr(const cr_fleet_result* result, const int64_t** data,
                                        size_t* len);
CR_API int32_t cr_fleet_result_edges(const cr_fleet_result* result, const int64_t** data,
                                     size_t* len);
CR_API int32_t cr_fleet_result_coef_ptr(const cr_fleet_result* result, const int64_t** data,
                                        size_t* len);
CR_API int32_t cr_fleet_result_coef_row(const cr_fleet_result* result, const int64_t** data,
                                        size_t* len);
CR_API int32_t cr_fleet_result_coef_value(const cr_fleet_result* result, const double** data,
                                          size_t* len);

/* ---------------------------------------------------------- vessel result */

CR_API void cr_vessel_result_free(cr_vessel_result* result);
CR_API int32_t cr_vessel_result_summary(const cr_vessel_result* result, int32_t* status,
                                        int32_t* exact, double* best_reduced_cost,
                                        double* lower_bound, cr_solve_stats* labels);
/* Same layout as the per-column arrays of a fleet result, for one vessel. */
CR_API int32_t cr_vessel_result_original_cost(const cr_vessel_result* result,
                                              const double** data, size_t* len);
CR_API int32_t cr_vessel_result_reduced_cost(const cr_vessel_result* result, const double** data,
                                             size_t* len);
CR_API int32_t cr_vessel_result_resources(const cr_vessel_result* result, const double** data,
                                          size_t* len);
CR_API int32_t cr_vessel_result_edge_ptr(const cr_vessel_result* result, const int64_t** data,
                                         size_t* len);
CR_API int32_t cr_vessel_result_edges(const cr_vessel_result* result, const int64_t** data,
                                      size_t* len);
CR_API int32_t cr_vessel_result_coef_ptr(const cr_vessel_result* result, const int64_t** data,
                                         size_t* len);
CR_API int32_t cr_vessel_result_coef_row(const cr_vessel_result* result, const int64_t** data,
                                         size_t* len);
CR_API int32_t cr_vessel_result_coef_value(const cr_vessel_result* result,
                                           const double** data, size_t* len);

#ifdef __cplusplus
}
#endif

#endif /* CELERISROUTE_C_API_H */
