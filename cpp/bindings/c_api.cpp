// Flat C ABI over the native core (see c_api.h). Like python.cpp, this file
// only moves contiguous buffers across and translates errors; argument
// normalisation and the public object model live in the calling language.
#include "celerisroute/c_api.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <exception>
#include <memory>
#include <mutex>
#include <new>
#include <span>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include "celerisroute/dag_solver.hpp"
#include "celerisroute/graph.hpp"
#include "celerisroute/pricing_engine.hpp"
#include "celerisroute/pricing_fleet.hpp"

#ifndef CELERISROUTE_VERSION
#define CELERISROUTE_VERSION "unknown"
#endif

using namespace celerisroute;

// ------------------------------------------------------------------ handles

struct cr_builder {
    explicit cr_builder(std::uint64_t num_vertices) : builder(num_vertices) {}
    GraphBuilder builder;
    std::vector<ResourceSpec> declared;
    mutable std::mutex mutex;
};

struct cr_network {
    std::shared_ptr<const CompiledGraph> graph;
};

struct cr_engine {
    std::shared_ptr<const CompiledGraph> graph;
    std::shared_ptr<PricingEngine> engine;
    // A copy of the dual matrix in edge order, for cr_engine_reduced_costs.
    std::size_t num_rows = 0;
    std::vector<std::int64_t> colptr;
    std::vector<std::int64_t> rowval;
    std::vector<double> nzval;
};

struct cr_fleet {
    std::shared_ptr<const CompiledGraph> graph;
    std::shared_ptr<PricingFleet> fleet;
};

struct cr_solution {
    std::vector<Solution> paths;
};

struct cr_pricing_result {
    PricingResult result;
    std::string error;
};

struct cr_fleet_result {
    FleetResult result;
};

struct cr_vessel_result {
    VesselPriceResult result;
};

namespace {

// Errors that map to their own status codes. Everything that is a
// std::invalid_argument maps to CR_ERR_INVALID_ARGUMENT.
struct CycleError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct ConfigurationError : std::runtime_error {
    using std::runtime_error::runtime_error;
};
struct NotImplemented : std::runtime_error {
    using std::runtime_error::runtime_error;
};

thread_local std::string last_error;

int32_t fail(int32_t code, const char* message) {
    try {
        last_error = message;
    } catch (...) {
        // Out of memory while recording the message: the code still says enough.
    }
    return code;
}

// Runs `body`, translating every exception into a status code. Nothing
// unwinds past this point.
template <class Body>
int32_t guarded(Body&& body) noexcept {
    try {
        body();
        return CR_OK;
    } catch (const CycleError& error) {
        return fail(CR_ERR_CYCLE, error.what());
    } catch (const ConfigurationError& error) {
        return fail(CR_ERR_CONFIGURATION, error.what());
    } catch (const NotImplemented& error) {
        return fail(CR_ERR_NOT_IMPLEMENTED, error.what());
    } catch (const std::invalid_argument& error) {
        return fail(CR_ERR_INVALID_ARGUMENT, error.what());
    } catch (const std::out_of_range& error) {
        return fail(CR_ERR_INVALID_ARGUMENT, error.what());
    } catch (const std::bad_alloc&) {
        return fail(CR_ERR_INTERNAL, "out of memory");
    } catch (const std::exception& error) {
        return fail(CR_ERR_INTERNAL, error.what());
    } catch (...) {
        return fail(CR_ERR_INTERNAL, "unknown error");
    }
}

template <class T>
T& deref(T* pointer, const char* what) {
    if (pointer == nullptr) throw std::invalid_argument(std::string(what) + " is NULL");
    return *pointer;
}

template <class T>
void require_out(T* pointer) {
    if (pointer == nullptr) throw std::invalid_argument("output pointer is NULL");
}

template <class T>
std::span<const T> span_of(const T* data, std::size_t len, const char* what) {
    if (len == 0) return {};
    if (data == nullptr) throw std::invalid_argument(std::string(what) + " is NULL");
    return {data, len};
}

template <class T>
void expose(const std::vector<T>& values, const T** data, std::size_t* len) {
    require_out(data);
    require_out(len);
    *data = values.data();
    *len = values.size();
}

template <class T>
void expose(std::span<const T> values, const T** data, std::size_t* len) {
    require_out(data);
    require_out(len);
    *data = values.data();
    *len = values.size();
}

void require_acyclic(const CompiledGraph& graph) {
    if (!graph.topology().acyclic) {
        throw CycleError("the graph contains a directed cycle, but the solvers require an "
                         "acyclic graph. Break cycles by expanding states with a monotone "
                         "component such as time or phase.");
    }
}

VertexId checked_vertex(std::uint32_t v, std::uint32_t num_vertices, const char* role) {
    if (v >= num_vertices) {
        throw std::invalid_argument(std::string(role) + " vertex id " + std::to_string(v) +
                                    " is outside [0, " + std::to_string(num_vertices) + ")");
    }
    return v;
}

// The same rules as Network._resolve_algorithm in the Python package.
Algorithm resolve_algorithm(const CompiledGraph& graph, int32_t algorithm, bool unconstrained) {
    const bool constrained = !graph.resources().tracked.empty();
    switch (algorithm) {
        case CR_ALGORITHM_AUTO:
            return constrained && !unconstrained ? Algorithm::Rcsp : Algorithm::Dag;
        case CR_ALGORITHM_RCSP:
            if (unconstrained) {
                throw std::invalid_argument("unconstrained=true contradicts algorithm rcsp; use "
                                            "the dag algorithm to ignore the resource bounds");
            }
            return Algorithm::Rcsp;
        case CR_ALGORITHM_DAG:
            if (constrained && !unconstrained) {
                std::string names;
                for (const std::uint32_t column : graph.resources().tracked) {
                    if (!names.empty()) names += ", ";
                    names += graph.resources().names[column];
                }
                throw std::invalid_argument(
                    "algorithm dag ignores resource bounds, but this graph constrains [" + names +
                    "]. Use algorithm rcsp (or auto) to respect them, or pass "
                    "unconstrained=true to ignore them deliberately");
            }
            return Algorithm::Dag;
        default:
            throw std::invalid_argument("unknown algorithm code " + std::to_string(algorithm));
    }
}

void check_dominance_tolerance(double tolerance) {
    if (!(tolerance >= 0.0) || std::isinf(tolerance)) {
        throw std::invalid_argument("dominance_tolerance must be a finite number >= 0");
    }
}

void check_max_paths(Algorithm algorithm, std::uint32_t max_paths) {
    if (max_paths == 0) throw std::invalid_argument("max_paths must be at least 1");
    if (max_paths > 1 && algorithm == Algorithm::Rcsp) {
        throw NotImplemented(
            "max_paths > 1 is not implemented for algorithm rcsp: the Boost RCSP backend returns "
            "the Pareto front of nondominated paths, which does not contain the 2nd, 3rd, ... "
            "cheapest feasible paths in general, so an exact K-best answer cannot be derived "
            "from it. Use max_paths=1 (exact), or the dag algorithm (exact K best paths) if the "
            "pricing problem has no binding resources.");
    }
}

void check_tolerance(double tolerance) {
    if (!(tolerance >= 0.0) || std::isinf(tolerance)) {
        throw std::invalid_argument("tolerance must be a finite number >= 0");
    }
}

// A CSC matrix of `ncols` columns; an empty matrix may come without colptr.
SparseColumns sparse_columns(std::size_t num_rows, std::size_t ncols, std::size_t expected_cols,
                             const std::int64_t* colptr, const std::int64_t* rowval,
                             const double* nzval, std::size_t nnz,
                             std::vector<std::int64_t>& zero_colptr) {
    if (ncols != expected_cols) {
        throw std::invalid_argument("dual_matrix must have one column per edge: expected " +
                                    std::to_string(expected_cols) + " columns, got " +
                                    std::to_string(ncols));
    }
    SparseColumns a;
    a.num_rows = num_rows;
    if (colptr == nullptr) {
        if (nnz != 0) throw std::invalid_argument("dual_matrix colptr is NULL");
        zero_colptr.assign(expected_cols + 1, 0);
        a.indptr = zero_colptr;
    } else {
        a.indptr = {colptr, expected_cols + 1};
    }
    a.indices = span_of(rowval, nnz, "dual_matrix rowval");
    a.data = span_of(nzval, nnz, "dual_matrix nzval");
    return a;
}

void write_stats(const SolveStats& s, cr_solve_stats* out) {
    require_out(out);
    out->solve_seconds = s.solve_seconds;
    out->labels_created = s.labels_created;
    out->labels_extended = s.labels_extended;
    out->labels_dominated = s.labels_dominated;
    out->labels_infeasible = s.labels_infeasible;
    out->max_active_labels = s.max_active_labels;
    out->pareto_labels = s.pareto_labels;
}

const Solution& solution_at(const cr_solution* solution, std::size_t index) {
    const cr_solution& s = deref(solution, "solution");
    if (index >= s.paths.size()) throw std::invalid_argument("solution index is out of range");
    return s.paths[index];
}

// The K cheapest paths of a whole network; the core's own K-best routine on
// the cached CSR, which CompiledGraph::solve does not expose.
std::vector<Solution> solve_k_best(const CompiledGraph& graph, VertexId source, VertexId target,
                                   std::uint32_t k) {
    const auto start = std::chrono::steady_clock::now();
    const Csr& csr = graph.topology().csr;
    KBestWorkspace workspace;
    std::vector<PathResult> found;
    if (is_reachable(csr, source, target)) {
        found = solve_dag_k_best(csr, graph.slot_cost().data(), source, target, k, workspace);
    }
    const double seconds =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    std::vector<Solution> paths;
    for (const PathResult& path : found) {
        Solution solution;
        solution.status = path.status;
        solution.cost = path.cost;
        solution.edges.reserve(path.slots.size());
        for (const Slot slot : path.slots) solution.edges.push_back(csr.slot_edge[slot]);
        solution.resources = graph.path_resources(solution.edges);
        solution.stats.solve_seconds = seconds;
        paths.push_back(std::move(solution));
    }
    if (paths.empty()) {
        Solution none;
        none.status = Status::Unreachable;
        none.stats.solve_seconds = seconds;
        paths.push_back(std::move(none));
    }
    return paths;
}

}  // namespace

extern "C" {

// ------------------------------------------------------------------ library

int32_t cr_abi_version(void) { return CR_ABI_VERSION; }

const char* cr_core_version(void) { return CELERISROUTE_VERSION; }

int32_t cr_tbb_available(void) { return tbb_available() ? 1 : 0; }

const char* cr_tbb_version(void) {
    static const std::string version = [] {
        try {
            return tbb_runtime_version();
        } catch (...) {
            return std::string();
        }
    }();
    return version.c_str();
}

const char* cr_last_error(void) { return last_error.c_str(); }

uint32_t cr_hardware_threads(void) { return std::max(1u, std::thread::hardware_concurrency()); }

// ------------------------------------------------------------------ builder

int32_t cr_builder_create(uint64_t num_vertices, cr_builder** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        *out = new cr_builder(num_vertices);
    });
}

void cr_builder_free(cr_builder* builder) { delete builder; }

int32_t cr_builder_num_vertices(const cr_builder* builder, uint32_t* out) {
    return guarded([&] {
        require_out(out);
        const cr_builder& b = deref(builder, "builder");
        const std::lock_guard<std::mutex> lock(b.mutex);
        *out = b.builder.num_vertices();
    });
}

int32_t cr_builder_num_edges(const cr_builder* builder, uint32_t* out) {
    return guarded([&] {
        require_out(out);
        const cr_builder& b = deref(builder, "builder");
        const std::lock_guard<std::mutex> lock(b.mutex);
        *out = b.builder.num_edges();
    });
}

int32_t cr_builder_add_resource(cr_builder* builder, const char* name, double lower, double upper,
                                double initial, int32_t sense) {
    return guarded([&] {
        cr_builder& b = deref(builder, "builder");
        if (name == nullptr || name[0] == '\0') {
            throw std::invalid_argument("a resource name must be a nonempty string");
        }
        const std::string label = std::string("resource '") + name + "'";
        if (sense != CR_SENSE_CUMULATIVE) {
            throw NotImplemented(label + ": only the cumulative sense is supported (additive, "
                                         "nonnegative increments, upper-bounded)");
        }
        if (std::isnan(lower) || std::isnan(upper) || std::isnan(initial)) {
            throw std::invalid_argument(label + ": bounds and initial value must not be NaN");
        }
        if (std::isinf(initial)) throw std::invalid_argument(label + ": initial must be finite");
        if (lower > upper) {
            throw std::invalid_argument(label + ": lower (" + std::to_string(lower) +
                                        ") exceeds upper (" + std::to_string(upper) + ")");
        }
        if (!(lower <= initial && initial <= upper)) {
            throw std::invalid_argument(label + ": initial (" + std::to_string(initial) +
                                        ") must lie within [lower, upper]");
        }
        const std::lock_guard<std::mutex> lock(b.mutex);
        for (const ResourceSpec& spec : b.declared) {
            if (spec.name == name) throw std::invalid_argument(label + " is already declared");
        }
        b.declared.push_back(ResourceSpec{name, lower, upper, initial});
    });
}

int32_t cr_builder_num_resources(const cr_builder* builder, size_t* out) {
    return guarded([&] {
        require_out(out);
        const cr_builder& b = deref(builder, "builder");
        const std::lock_guard<std::mutex> lock(b.mutex);
        *out = b.declared.size();
    });
}

int32_t cr_builder_add_edges(cr_builder* builder, size_t count, const int64_t* source,
                             const int64_t* target, const double* cost, size_t num_resources,
                             const char* const* names, const double* const* columns,
                             uint32_t* out_first) {
    return guarded([&] {
        require_out(out_first);
        cr_builder& b = deref(builder, "builder");
        std::vector<std::string> resource_names;
        std::vector<std::span<const double>> values;
        resource_names.reserve(num_resources);
        values.reserve(num_resources);
        for (std::size_t r = 0; r < num_resources; ++r) {
            if (names == nullptr || names[r] == nullptr || names[r][0] == '\0') {
                throw std::invalid_argument("resource names must be nonempty strings");
            }
            resource_names.emplace_back(names[r]);
            values.push_back(span_of(columns == nullptr ? nullptr : columns[r], count,
                                     "resource column"));
        }
        const std::lock_guard<std::mutex> lock(b.mutex);
        *out_first = b.builder.add_edges(span_of(source, count, "source"),
                                         span_of(target, count, "target"),
                                         span_of(cost, count, "cost"), resource_names, values);
    });
}

int32_t cr_builder_num_resource_names(const cr_builder* builder, size_t* out) {
    return guarded([&] {
        require_out(out);
        const cr_builder& b = deref(builder, "builder");
        const std::lock_guard<std::mutex> lock(b.mutex);
        *out = b.builder.resource_names().size();
    });
}

int32_t cr_builder_resource_name(const cr_builder* builder, size_t index, const char** out) {
    return guarded([&] {
        require_out(out);
        const cr_builder& b = deref(builder, "builder");
        const std::lock_guard<std::mutex> lock(b.mutex);
        const std::vector<std::string>& names = b.builder.resource_names();
        if (index >= names.size()) throw std::invalid_argument("resource index is out of range");
        *out = names[index].c_str();
    });
}

int32_t cr_builder_compile(const cr_builder* builder, cr_network** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        const cr_builder& b = deref(builder, "builder");
        const std::lock_guard<std::mutex> lock(b.mutex);
        std::string undeclared;
        for (const std::string& name : b.builder.resource_names()) {
            const bool known = std::any_of(b.declared.begin(), b.declared.end(),
                                           [&](const ResourceSpec& s) { return s.name == name; });
            if (!known) undeclared += (undeclared.empty() ? "'" : ", '") + name + "'";
        }
        if (!undeclared.empty()) {
            throw std::invalid_argument(
                "edges use the resource(s) [" + undeclared + "], which were never declared. "
                "Declare each with a Resource(name, upper=...); a resource with the default "
                "upper=inf is only accumulated and reported");
        }
        auto graph = b.builder.compile(b.declared);
        *out = new cr_network{std::move(graph)};
    });
}

// ------------------------------------------------------------------ network

void cr_network_free(cr_network* network) { delete network; }

int32_t cr_network_num_vertices(const cr_network* network, uint32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(network, "network").graph->topology().num_vertices;
    });
}

int32_t cr_network_num_edges(const cr_network* network, uint32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(network, "network").graph->topology().num_edges();
    });
}

int32_t cr_network_is_acyclic(const cr_network* network, int32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(network, "network").graph->topology().acyclic ? 1 : 0;
    });
}

int32_t cr_network_cycle(const cr_network* network, const uint32_t** data, size_t* len) {
    return guarded(
        [&] { expose(deref(network, "network").graph->topology().cycle, data, len); });
}

int32_t cr_network_topological_order(const cr_network* network, const uint32_t** data,
                                     size_t* len) {
    return guarded(
        [&] { expose(deref(network, "network").graph->topology().csr.topo_order, data, len); });
}

int32_t cr_network_edge_source(const cr_network* network, const uint32_t** data, size_t* len) {
    return guarded(
        [&] { expose(deref(network, "network").graph->topology().edge_source, data, len); });
}

int32_t cr_network_edge_target(const cr_network* network, const uint32_t** data, size_t* len) {
    return guarded(
        [&] { expose(deref(network, "network").graph->topology().edge_target, data, len); });
}

int32_t cr_network_edge_cost(const cr_network* network, const double** data, size_t* len) {
    return guarded([&] { expose(deref(network, "network").graph->edge_cost(), data, len); });
}

int32_t cr_network_num_resources(const cr_network* network, size_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(network, "network").graph->resources().num_columns();
    });
}

int32_t cr_network_resource_info(const cr_network* network, size_t column, const char** name,
                                 double* lower, double* upper, double* initial, int32_t* declared,
                                 int32_t* tracked) {
    return guarded([&] {
        const ResourceTable& table = deref(network, "network").graph->resources();
        if (column >= table.num_columns()) {
            throw std::invalid_argument("resource column is out of range");
        }
        if (name != nullptr) *name = table.names[column].c_str();
        if (lower != nullptr) *lower = table.lower[column];
        if (upper != nullptr) *upper = table.upper[column];
        if (initial != nullptr) *initial = table.initial[column];
        if (declared != nullptr) *declared = table.declared[column] != 0 ? 1 : 0;
        if (tracked != nullptr) {
            *tracked = std::find(table.tracked.begin(), table.tracked.end(), column) !=
                               table.tracked.end()
                           ? 1
                           : 0;
        }
    });
}

int32_t cr_network_resource_column(const cr_network* network, const char* name, size_t* out) {
    return guarded([&] {
        require_out(out);
        if (name == nullptr) throw std::invalid_argument("resource name is NULL");
        const ResourceTable& table = deref(network, "network").graph->resources();
        const auto it = std::find(table.names.begin(), table.names.end(), name);
        if (it == table.names.end()) {
            throw std::invalid_argument(std::string("unknown resource '") + name + "'");
        }
        *out = static_cast<std::size_t>(it - table.names.begin());
    });
}

int32_t cr_network_edge_resource(const cr_network* network, size_t column, const double** data,
                                 size_t* len) {
    return guarded([&] {
        const ResourceTable& table = deref(network, "network").graph->resources();
        if (column >= table.num_columns()) {
            throw std::invalid_argument("resource column is out of range");
        }
        expose(table.edge_delta[column], data, len);
    });
}

int32_t cr_network_with_costs(const cr_network* network, const double* cost, size_t len,
                              cr_network** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        const cr_network& n = deref(network, "network");
        auto graph = n.graph->with_costs(span_of(cost, len, "cost"));
        *out = new cr_network{std::move(graph)};
    });
}

int32_t cr_network_resolve_algorithm(const cr_network* network, int32_t algorithm,
                                     int32_t unconstrained, int32_t* out) {
    return guarded([&] {
        require_out(out);
        const cr_network& n = deref(network, "network");
        *out = static_cast<int32_t>(resolve_algorithm(*n.graph, algorithm, unconstrained != 0));
    });
}

int32_t cr_network_solve(const cr_network* network, uint32_t source, uint32_t target,
                         int32_t algorithm, int32_t unconstrained, double dominance_tolerance,
                         uint32_t max_paths, cr_solution** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        const cr_network& n = deref(network, "network");
        const CompiledGraph& graph = *n.graph;
        const Algorithm algo = resolve_algorithm(graph, algorithm, unconstrained != 0);
        require_acyclic(graph);
        const std::uint32_t num_vertices = graph.topology().num_vertices;
        const VertexId s = checked_vertex(source, num_vertices, "source");
        const VertexId t = checked_vertex(target, num_vertices, "target");
        check_dominance_tolerance(dominance_tolerance);
        check_max_paths(algo, max_paths);
        auto solution = std::make_unique<cr_solution>();
        if (max_paths > 1) {
            solution->paths = solve_k_best(graph, s, t, max_paths);
        } else {
            RcspOptions options;
            options.dominance_tolerance = dominance_tolerance;
            solution->paths.push_back(graph.solve(s, t, algo, options));
        }
        *out = solution.release();
    });
}

// ----------------------------------------------------------------- solution

void cr_solution_free(cr_solution* solution) { delete solution; }

int32_t cr_solution_count(const cr_solution* solution, size_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(solution, "solution").paths.size();
    });
}

int32_t cr_solution_status(const cr_solution* solution, size_t index, int32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = static_cast<int32_t>(solution_at(solution, index).status);
    });
}

int32_t cr_solution_cost(const cr_solution* solution, size_t index, double* out) {
    return guarded([&] {
        require_out(out);
        *out = solution_at(solution, index).cost;
    });
}

int32_t cr_solution_edges(const cr_solution* solution, size_t index, const uint32_t** data,
                          size_t* len) {
    return guarded([&] { expose(solution_at(solution, index).edges, data, len); });
}

int32_t cr_solution_resources(const cr_solution* solution, size_t index, const double** data,
                              size_t* len) {
    return guarded([&] { expose(solution_at(solution, index).resources, data, len); });
}

int32_t cr_solution_stats(const cr_solution* solution, size_t index, cr_solve_stats* out) {
    return guarded([&] { write_stats(solution_at(solution, index).stats, out); });
}

// ----------------------------------------------------------- pricing engine

int32_t cr_engine_create(const cr_network* network, uint32_t source, uint32_t target,
                         int32_t algorithm, int32_t unconstrained, size_t num_rows, size_t ncols,
                         const int64_t* colptr, const int64_t* rowval, const double* nzval,
                         size_t nnz, double fixed_cost, const int64_t* fixed_index,
                         const double* fixed_value, size_t fixed_len, double dominance_tolerance,
                         cr_engine** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        const cr_network& n = deref(network, "network");
        const CompiledGraph& graph = *n.graph;
        const Algorithm algo = resolve_algorithm(graph, algorithm, unconstrained != 0);
        require_acyclic(graph);
        const std::uint32_t num_vertices = graph.topology().num_vertices;
        const VertexId s = checked_vertex(source, num_vertices, "source");
        const VertexId t = checked_vertex(target, num_vertices, "target");
        check_dominance_tolerance(dominance_tolerance);
        if (!std::isfinite(fixed_cost)) throw std::invalid_argument("fixed_cost must be finite");

        auto engine = std::make_unique<cr_engine>();
        engine->graph = n.graph;
        engine->num_rows = num_rows;
        std::vector<std::int64_t> zero_colptr;
        const SparseColumns a = sparse_columns(num_rows, ncols, graph.topology().num_edges(),
                                               colptr, rowval, nzval, nnz, zero_colptr);
        engine->colptr.assign(a.indptr.begin(), a.indptr.end());
        engine->rowval.assign(a.indices.begin(), a.indices.end());
        engine->nzval.assign(a.data.begin(), a.data.end());
        const SparseColumns copy{num_rows, engine->colptr, engine->rowval, engine->nzval};
        RcspOptions options;
        options.dominance_tolerance = dominance_tolerance;
        engine->engine = std::make_shared<PricingEngine>(
            n.graph, s, t, algo, copy, fixed_cost, span_of(fixed_index, fixed_len, "fixed_index"),
            span_of(fixed_value, fixed_len, "fixed_value"), options);
        *out = engine.release();
    });
}

void cr_engine_free(cr_engine* engine) { delete engine; }

int32_t cr_engine_info(const cr_engine* engine, int32_t* algorithm, size_t* num_constraints,
                       int32_t* target_reachable, uint32_t* active_vertices,
                       uint32_t* active_edges) {
    return guarded([&] {
        const PricingEngine& e = *deref(engine, "engine").engine;
        if (algorithm != nullptr) *algorithm = static_cast<int32_t>(e.algorithm());
        if (num_constraints != nullptr) *num_constraints = e.num_constraints();
        if (target_reachable != nullptr) *target_reachable = e.target_reachable() ? 1 : 0;
        if (active_vertices != nullptr) *active_vertices = e.active_vertices();
        if (active_edges != nullptr) *active_edges = e.active_edges();
    });
}

int32_t cr_engine_reduced_costs(const cr_engine* engine, const double* duals, size_t len,
                                double* out, size_t out_len) {
    return guarded([&] {
        const cr_engine& e = deref(engine, "engine");
        const std::span<const double> cost = e.graph->edge_cost();
        if (len != e.num_rows) {
            throw std::invalid_argument("expected " + std::to_string(e.num_rows) +
                                        " dual values (one per master constraint), got " +
                                        std::to_string(len));
        }
        if (out_len != cost.size()) {
            throw std::invalid_argument("the output must have one entry per edge");
        }
        const std::span<const double> pi = span_of(duals, len, "duals");
        if (out == nullptr && out_len > 0) throw std::invalid_argument("output pointer is NULL");
        for (std::size_t edge = 0; edge < cost.size(); ++edge) {
            double reduced = cost[edge];
            for (std::int64_t j = e.colptr[edge]; j < e.colptr[edge + 1]; ++j) {
                reduced -= e.nzval[j] * pi[e.rowval[j]];
            }
            out[edge] = reduced;
        }
    });
}

int32_t cr_engine_solve(cr_engine* engine, const double* duals, size_t len, uint32_t max_paths,
                        int32_t negative_only, double tolerance, cr_pricing_result** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        cr_engine& e = deref(engine, "engine");
        check_max_paths(e.engine->algorithm(), max_paths);
        check_tolerance(tolerance);
        if (len != e.engine->num_constraints()) {
            throw std::invalid_argument("expected " + std::to_string(e.engine->num_constraints()) +
                                        " dual values (one per master constraint), got " +
                                        std::to_string(len));
        }
        auto result = std::make_unique<cr_pricing_result>();
        result->result =
            e.engine->solve(span_of(duals, len, "duals"), max_paths, negative_only != 0, tolerance);
        *out = result.release();
    });
}

int32_t cr_solve_batch(cr_engine* const* engines, size_t count, const double* const* duals,
                       const size_t* dual_len, size_t num_duals, uint32_t max_paths,
                       int32_t negative_only, double tolerance, uint32_t threads,
                       cr_pricing_result** out) {
    return guarded([&] {
        if (count == 0) return;
        if (out == nullptr) throw std::invalid_argument("output array is NULL");
        std::fill(out, out + count, nullptr);
        if (engines == nullptr) throw std::invalid_argument("engines is NULL");
        if (num_duals != 1 && num_duals != count) {
            throw std::invalid_argument("pass one dual vector shared by every engine, or one "
                                        "per engine");
        }
        if (duals == nullptr || dual_len == nullptr) throw std::invalid_argument("duals is NULL");
        check_tolerance(tolerance);
        std::vector<PricingEngine*> native;
        native.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            PricingEngine* engine = deref(engines[i], "engine").engine.get();
            check_max_paths(engine->algorithm(), max_paths);
            const std::size_t expected = engine->num_constraints();
            const std::size_t given = dual_len[num_duals == 1 ? 0 : i];
            if (given != expected) {
                throw std::invalid_argument("engines[" + std::to_string(i) + "]: expected " +
                                            std::to_string(expected) + " dual values, got " +
                                            std::to_string(given));
            }
            native.push_back(engine);
        }
        std::vector<std::vector<double>> copies;
        copies.reserve(num_duals);
        for (std::size_t i = 0; i < num_duals; ++i) {
            const std::span<const double> pi = span_of(duals[i], dual_len[i], "duals");
            copies.emplace_back(pi.begin(), pi.end());
        }
        const std::vector<std::span<const double>> spans(copies.begin(), copies.end());
        BatchOutcome outcome =
            solve_batch(native, spans, max_paths, negative_only != 0, tolerance, threads);

        std::vector<std::unique_ptr<cr_pricing_result>> results(count);
        for (std::size_t i = 0; i < count; ++i) {
            results[i] = std::make_unique<cr_pricing_result>();
            if (outcome.errors[i].empty()) {
                results[i]->result = std::move(outcome.results[i]);
            } else {
                results[i]->error = std::move(outcome.errors[i]);
            }
        }
        for (std::size_t i = 0; i < count; ++i) out[i] = results[i].release();
    });
}

void cr_pricing_result_free(cr_pricing_result* result) { delete result; }

int32_t cr_pricing_result_error(const cr_pricing_result* result, const char** out) {
    return guarded([&] {
        require_out(out);
        *out = deref(result, "pricing result").error.c_str();
    });
}

int32_t cr_pricing_result_status(const cr_pricing_result* result, int32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = static_cast<int32_t>(deref(result, "pricing result").result.status);
    });
}

int32_t cr_pricing_result_best_reduced_cost(const cr_pricing_result* result, double* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(result, "pricing result").result.best_reduced_cost;
    });
}

int32_t cr_pricing_result_num_columns(const cr_pricing_result* result, size_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(result, "pricing result").result.columns.size();
    });
}

int32_t cr_pricing_result_column(const cr_pricing_result* result, size_t index,
                                 const uint32_t** edges, size_t* num_edges, double* original_cost,
                                 double* reduced_cost, const double** resources,
                                 size_t* num_resources, const int64_t** coef_row,
                                 const double** coef_value, size_t* num_coefs) {
    return guarded([&] {
        const PricingResult& r = deref(result, "pricing result").result;
        if (index >= r.columns.size()) throw std::invalid_argument("column index is out of range");
        const PricingColumn& column = r.columns[index];
        expose(column.edges, edges, num_edges);
        expose(column.resources, resources, num_resources);
        expose(column.coef_index, coef_row, num_coefs);
        require_out(coef_value);
        *coef_value = column.coef_value.data();
        require_out(original_cost);
        require_out(reduced_cost);
        *original_cost = column.original_cost;
        *reduced_cost = column.reduced_cost;
    });
}

int32_t cr_pricing_result_stats(const cr_pricing_result* result, double* update_seconds,
                                double* solve_seconds, double* reconstruct_seconds,
                                cr_solve_stats* labels) {
    return guarded([&] {
        const PricingStats& s = deref(result, "pricing result").result.stats;
        if (update_seconds != nullptr) *update_seconds = s.update_seconds;
        if (solve_seconds != nullptr) *solve_seconds = s.solve_seconds;
        if (reconstruct_seconds != nullptr) *reconstruct_seconds = s.reconstruct_seconds;
        if (labels != nullptr) write_stats(s.labels, labels);
    });
}

// -------------------------------------------------------------------- fleet

int32_t cr_fleet_create(const cr_network* network, int32_t algorithm, int32_t unconstrained,
                        size_t num_rows, const int64_t* colptr, const int64_t* rowval,
                        const double* nzval, size_t nnz, size_t width, const int64_t* row,
                        const double* value, size_t indexed_len, int32_t scheduler,
                        int32_t partitioner, uint32_t threads, int32_t per_vessel_update,
                        double dominance_tolerance, uint64_t bound_cache_bytes, cr_fleet** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        const cr_network& n = deref(network, "network");
        const CompiledGraph& graph = *n.graph;
        FleetOptions options;
        options.algorithm = resolve_algorithm(graph, algorithm, unconstrained != 0);
        require_acyclic(graph);
        check_dominance_tolerance(dominance_tolerance);
        options.rcsp.dominance_tolerance = dominance_tolerance;
        if (scheduler == CR_SCHEDULER_AUTO) {
            scheduler = tbb_available() ? CR_SCHEDULER_TBB : CR_SCHEDULER_THREADS;
        }
        if (scheduler != CR_SCHEDULER_THREADS && scheduler != CR_SCHEDULER_TBB) {
            throw std::invalid_argument("unknown scheduler code " + std::to_string(scheduler));
        }
        if (scheduler == CR_SCHEDULER_TBB && !tbb_available()) {
            throw ConfigurationError(
                "the tbb scheduler was requested, but this build of celerisroute has no oneTBB "
                "support. Install oneTBB and rebuild, or use the threads scheduler");
        }
        if (partitioner < CR_PARTITIONER_AUTO || partitioner > CR_PARTITIONER_STATIC) {
            throw std::invalid_argument("unknown partitioner code " + std::to_string(partitioner));
        }
        options.scheduler = static_cast<Scheduler>(scheduler);
        options.partitioner = static_cast<Partitioner>(partitioner);
        options.threads = threads;
        options.per_vessel_update = per_vessel_update != 0;
        options.bound_cache_bytes = static_cast<std::size_t>(bound_cache_bytes);

        const std::size_t num_edges = graph.topology().num_edges();
        DualCoefficients coefficients;
        coefficients.num_rows = num_rows;
        std::vector<std::int64_t> zero_colptr;
        if (width == 0) {
            coefficients.sparse = sparse_columns(num_rows, num_edges, num_edges, colptr, rowval,
                                                 nzval, nnz, zero_colptr);
        } else {
            coefficients.width = width;
            coefficients.row = span_of(row, indexed_len, "row");
            coefficients.value = span_of(value, indexed_len, "value");
        }
        auto fleet = std::make_unique<cr_fleet>();
        fleet->graph = n.graph;
        fleet->fleet = std::make_shared<PricingFleet>(n.graph, coefficients, options);
        *out = fleet.release();
    });
}

void cr_fleet_free(cr_fleet* fleet) { delete fleet; }

int32_t cr_fleet_add_vessels(cr_fleet* fleet, const cr_fleet_vessels* vessels,
                             size_t* out_first) {
    return guarded([&] {
        require_out(out_first);
        PricingFleet& f = *deref(fleet, "fleet").fleet;
        const cr_fleet_vessels& v = deref(vessels, "vessels");
        const std::size_t count = v.count;
        FleetVessels native;
        native.source = span_of(v.source, count, "source");
        native.target = span_of(v.target, count, "target");
        native.fixed_cost = span_of(v.fixed_cost, count, "fixed_cost");
        native.limits = span_of(v.limits, v.limits_len, "limits");
        native.fixed_ptr = span_of(v.fixed_ptr, count + 1, "fixed_ptr");
        native.fixed_row = span_of(v.fixed_row, v.fixed_len, "fixed_row");
        native.fixed_value = span_of(v.fixed_value, v.fixed_len, "fixed_value");
        native.offset_ptr = span_of(v.offset_ptr, count + 1, "offset_ptr");
        native.offset_edge = span_of(v.offset_edge, v.offset_len, "offset_edge");
        native.offset_value = span_of(v.offset_value, v.offset_len, "offset_value");
        native.coef_ptr = span_of(v.coef_ptr, count + 1, "coef_ptr");
        native.coef_edge = span_of(v.coef_edge, v.coef_len, "coef_edge");
        native.coef_row = span_of(v.coef_row, v.coef_len, "coef_row");
        native.coef_value = span_of(v.coef_value, v.coef_len, "coef_value");
        *out_first = f.add_vessels(native);
    });
}

int32_t cr_fleet_prepare(cr_fleet* fleet) {
    return guarded([&] { deref(fleet, "fleet").fleet->prepare(); });
}

int32_t cr_fleet_update_duals(cr_fleet* fleet, const double* duals, size_t len) {
    return guarded([&] {
        PricingFleet& f = *deref(fleet, "fleet").fleet;
        const std::span<const double> pi = span_of(duals, len, "duals");
        // Copied so the update cannot observe a concurrent edit by the caller.
        const std::vector<double> copy(pi.begin(), pi.end());
        f.update_duals(copy);
    });
}

int32_t cr_fleet_solve(cr_fleet* fleet, uint32_t max_paths, int32_t negative_only,
                       double tolerance, double time_limit, cr_fleet_result** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        PricingFleet& f = *deref(fleet, "fleet").fleet;
        check_max_paths(f.algorithm(), max_paths);
        check_tolerance(tolerance);
        auto result = std::make_unique<cr_fleet_result>();
        result->result = f.solve(max_paths, negative_only != 0, tolerance, time_limit);
        *out = result.release();
    });
}

int32_t cr_fleet_price(cr_fleet* fleet, const double* duals, size_t len, uint32_t max_paths,
                       int32_t negative_only, double tolerance, double time_limit,
                       cr_fleet_result** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        PricingFleet& f = *deref(fleet, "fleet").fleet;
        check_max_paths(f.algorithm(), max_paths);
        check_tolerance(tolerance);
        const std::span<const double> pi = span_of(duals, len, "duals");
        const std::vector<double> copy(pi.begin(), pi.end());
        auto result = std::make_unique<cr_fleet_result>();
        result->result = f.price(copy, max_paths, negative_only != 0, tolerance, time_limit);
        *out = result.release();
    });
}

int32_t cr_fleet_cancel(cr_fleet* fleet) {
    return guarded([&] { deref(fleet, "fleet").fleet->cancel(); });
}

int32_t cr_fleet_num_vessels(const cr_fleet* fleet, size_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(fleet, "fleet").fleet->num_vessels();
    });
}

int32_t cr_fleet_num_constraints(const cr_fleet* fleet, size_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(fleet, "fleet").fleet->num_constraints();
    });
}

int32_t cr_fleet_threads(const cr_fleet* fleet, uint32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(fleet, "fleet").fleet->threads();
    });
}

int32_t cr_fleet_algorithm(const cr_fleet* fleet, int32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = static_cast<int32_t>(deref(fleet, "fleet").fleet->algorithm());
    });
}

int32_t cr_fleet_scheduler(const cr_fleet* fleet, int32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = static_cast<int32_t>(deref(fleet, "fleet").fleet->scheduler());
    });
}

int32_t cr_fleet_prepared(const cr_fleet* fleet, int32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(fleet, "fleet").fleet->prepared() ? 1 : 0;
    });
}

int32_t cr_fleet_has_duals(const cr_fleet* fleet, int32_t* out) {
    return guarded([&] {
        require_out(out);
        *out = deref(fleet, "fleet").fleet->has_duals() ? 1 : 0;
    });
}

int32_t cr_fleet_reachable(cr_fleet* fleet, uint8_t* out, size_t len) {
    return guarded([&] {
        PricingFleet& f = *deref(fleet, "fleet").fleet;
        f.prepare();
        const std::vector<std::uint8_t> flags = f.reachable();
        if (len != flags.size()) {
            throw std::invalid_argument("the output must have one entry per vessel (" +
                                        std::to_string(flags.size()) + ")");
        }
        if (len > 0 && out == nullptr) throw std::invalid_argument("output pointer is NULL");
        std::copy(flags.begin(), flags.end(), out);
    });
}

int32_t cr_fleet_memory_get(const cr_fleet* fleet, cr_fleet_memory* out) {
    return guarded([&] {
        require_out(out);
        const FleetMemory memory = deref(fleet, "fleet").fleet->memory();
        out->shared_graph = memory.shared_graph;
        out->shared_pricing = memory.shared_pricing;
        out->vessels = memory.vessels;
        out->bound_cache = memory.bound_cache;
        out->workspaces = memory.workspaces;
        out->results = memory.results;
    });
}

int32_t cr_fleet_debug_fail_vessel(cr_fleet* fleet, int64_t vessel) {
    return guarded([&] {
        deref(fleet, "fleet").fleet->debug_fail_vessel(
            vessel < 0 ? kInvalid : static_cast<std::uint32_t>(vessel));
    });
}

int32_t cr_fleet_price_vessel(cr_fleet* fleet, size_t vessel, const double* edge_reduced_costs,
                              size_t len, const int64_t* forbidden, size_t forbidden_len,
                              const cr_vessel_price_options* options, cr_vessel_result** out) {
    return guarded([&] {
        require_out(out);
        *out = nullptr;
        cr_fleet& f = deref(fleet, "fleet");
        const cr_vessel_price_options& o = deref(options, "options");
        check_max_paths(f.fleet->algorithm(), o.max_paths);
        check_tolerance(o.tolerance);
        const std::uint32_t num_edges = f.graph->topology().num_edges();
        std::vector<EdgeId> removed;
        removed.reserve(forbidden_len);
        for (const std::int64_t edge : span_of(forbidden, forbidden_len, "forbidden")) {
            if (edge < 0 || edge >= static_cast<std::int64_t>(num_edges)) {
                throw std::invalid_argument("forbidden edge " + std::to_string(edge) +
                                            " is outside [0, " + std::to_string(num_edges) + ")");
            }
            removed.push_back(static_cast<EdgeId>(edge));
        }
        VesselPriceOptions native;
        native.max_paths = o.max_paths;
        native.negative_only = o.negative_only != 0;
        native.tolerance = o.tolerance;
        native.time_limit = o.time_limit;
        native.exclude_fixed = o.exclude_fixed != 0;
        auto result = std::make_unique<cr_vessel_result>();
        result->result = f.fleet->price_vessel(
            vessel, span_of(edge_reduced_costs, len, "edge_reduced_costs"), removed, native);
        *out = result.release();
    });
}

// ------------------------------------------------------------- fleet result

void cr_fleet_result_free(cr_fleet_result* result) { delete result; }

int32_t cr_fleet_result_info_get(const cr_fleet_result* result, cr_fleet_result_info* out) {
    return guarded([&] {
        require_out(out);
        const FleetResult& r = deref(result, "fleet result").result;
        out->update_seconds = r.update_seconds;
        out->solve_seconds = r.solve_seconds;
        out->assemble_seconds = r.assemble_seconds;
        out->num_failed = r.num_failed;
        out->num_interrupted = r.num_interrupted;
        out->threads = r.threads;
        out->cancelled = r.cancelled ? 1 : 0;
        out->timed_out = r.timed_out ? 1 : 0;
        out->reserved = 0;
        write_stats(r.labels, &out->labels);
    });
}

int32_t cr_fleet_result_error(const cr_fleet_result* result, size_t vessel, const char** out) {
    return guarded([&] {
        require_out(out);
        const FleetResult& r = deref(result, "fleet result").result;
        if (vessel >= r.errors.size()) throw std::invalid_argument("vessel index is out of range");
        *out = r.errors[vessel].c_str();
    });
}

#define CR_FLEET_ARRAY(function, type, field)                                                  \
    int32_t function(const cr_fleet_result* result, const type** data, size_t* len) {          \
        return guarded([&] { expose(deref(result, "fleet result").result.field, data, len); }); \
    }

CR_FLEET_ARRAY(cr_fleet_result_status, int8_t, status)
CR_FLEET_ARRAY(cr_fleet_result_best_reduced_cost, double, best_reduced_cost)
CR_FLEET_ARRAY(cr_fleet_result_vessel_seconds, double, vessel_seconds)
CR_FLEET_ARRAY(cr_fleet_result_column_ptr, int64_t, column_ptr)
CR_FLEET_ARRAY(cr_fleet_result_column_vessel, int64_t, column_vessel)
CR_FLEET_ARRAY(cr_fleet_result_original_cost, double, original_cost)
CR_FLEET_ARRAY(cr_fleet_result_reduced_cost, double, reduced_cost)
CR_FLEET_ARRAY(cr_fleet_result_resources, double, resources)
CR_FLEET_ARRAY(cr_fleet_result_edge_ptr, int64_t, edge_ptr)
CR_FLEET_ARRAY(cr_fleet_result_edges, int64_t, edges)
CR_FLEET_ARRAY(cr_fleet_result_coef_ptr, int64_t, coef_ptr)
CR_FLEET_ARRAY(cr_fleet_result_coef_row, int64_t, coef_row)
CR_FLEET_ARRAY(cr_fleet_result_coef_value, double, coef_value)

#undef CR_FLEET_ARRAY

// ------------------------------------------------------------ vessel result

void cr_vessel_result_free(cr_vessel_result* result) { delete result; }

int32_t cr_vessel_result_summary(const cr_vessel_result* result, int32_t* status, int32_t* exact,
                                 double* best_reduced_cost, double* lower_bound,
                                 cr_solve_stats* labels) {
    return guarded([&] {
        const VesselPriceResult& r = deref(result, "vessel result").result;
        if (status != nullptr) *status = static_cast<int32_t>(r.status);
        if (exact != nullptr) *exact = r.exact ? 1 : 0;
        if (best_reduced_cost != nullptr) *best_reduced_cost = r.best_reduced_cost;
        if (lower_bound != nullptr) *lower_bound = r.lower_bound;
        if (labels != nullptr) write_stats(r.labels, labels);
    });
}

#define CR_VESSEL_ARRAY(function, type, field)                                                  \
    int32_t function(const cr_vessel_result* result, const type** data, size_t* len) {          \
        return guarded([&] { expose(deref(result, "vessel result").result.field, data, len); }); \
    }

CR_VESSEL_ARRAY(cr_vessel_result_original_cost, double, original_cost)
CR_VESSEL_ARRAY(cr_vessel_result_reduced_cost, double, reduced_cost)
CR_VESSEL_ARRAY(cr_vessel_result_resources, double, resources)
CR_VESSEL_ARRAY(cr_vessel_result_edge_ptr, int64_t, edge_ptr)
CR_VESSEL_ARRAY(cr_vessel_result_edges, int64_t, edges)
CR_VESSEL_ARRAY(cr_vessel_result_coef_ptr, int64_t, coef_ptr)
CR_VESSEL_ARRAY(cr_vessel_result_coef_row, int64_t, coef_row)
CR_VESSEL_ARRAY(cr_vessel_result_coef_value, double, coef_value)

#undef CR_VESSEL_ARRAY

}  // extern "C"
