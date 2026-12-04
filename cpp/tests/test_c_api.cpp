// End-to-end tests of the C ABI. They drive the library only through
// c_api.h, on the README example and the fleet example of the guide, and
// check the numbers the Python tests and docs check.
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <string>
#include <utility>
#include <vector>

#include "celerisroute/c_api.h"

namespace {

int failures = 0;

#define CHECK(condition)                                                              \
    do {                                                                              \
        if (!(condition)) {                                                           \
            std::fprintf(stderr, "%s:%d: CHECK(%s) failed\n", __FILE__, __LINE__,     \
                         #condition);                                                 \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

#define CHECK_OK(call)                                                                \
    do {                                                                              \
        const int32_t status_ = (call);                                               \
        if (status_ != CR_OK) {                                                       \
            std::fprintf(stderr, "%s:%d: %s returned %d: %s\n", __FILE__, __LINE__,   \
                         #call, status_, cr_last_error());                            \
            ++failures;                                                               \
        }                                                                             \
    } while (0)

constexpr double inf = std::numeric_limits<double>::infinity();

// The README example: states (day 1..3) x (port A, B), id = (day - 1) * 2 + port.
cr_network* readme_network() {
    cr_builder* builder = nullptr;
    CHECK_OK(cr_builder_create(6, &builder));
    CHECK_OK(cr_builder_add_resource(builder, "fuel", 0.0, 10.0, 0.0, CR_SENSE_CUMULATIVE));
    const int64_t source[] = {0, 0, 2, 3};
    const int64_t target[] = {2, 3, 5, 5};
    const double cost[] = {1, 5, 9, 1};
    const double fuel[] = {1, 6, 6, 5};
    const char* names[] = {"fuel"};
    const double* columns[] = {fuel};
    uint32_t first = 99;
    CHECK_OK(cr_builder_add_edges(builder, 4, source, target, cost, 1, names, columns, &first));
    CHECK(first == 0);
    cr_network* network = nullptr;
    CHECK_OK(cr_builder_compile(builder, &network));
    cr_builder_free(builder);
    return network;
}

void test_library() {
    CHECK(cr_abi_version() == CR_ABI_VERSION);
    CHECK(std::strlen(cr_core_version()) > 0);
    CHECK(cr_tbb_available() == 0 || std::strlen(cr_tbb_version()) > 0);
    CHECK(cr_hardware_threads() >= 1);
}

void test_readme_solve() {
    cr_network* network = readme_network();
    uint32_t n = 0;
    CHECK_OK(cr_network_num_vertices(network, &n));
    CHECK(n == 6);
    CHECK_OK(cr_network_num_edges(network, &n));
    CHECK(n == 4);
    int32_t acyclic = 0;
    CHECK_OK(cr_network_is_acyclic(network, &acyclic));
    CHECK(acyclic == 1);
    size_t columns = 0;
    CHECK_OK(cr_network_num_resources(network, &columns));
    CHECK(columns == 1);
    const char* name = nullptr;
    double upper = 0;
    int32_t tracked = 0;
    CHECK_OK(cr_network_resource_info(network, 0, &name, nullptr, &upper, nullptr, nullptr,
                                      &tracked));
    CHECK(std::string(name) == "fuel" && upper == 10.0 && tracked == 1);

    int32_t algorithm = -1;
    CHECK_OK(cr_network_resolve_algorithm(network, CR_ALGORITHM_AUTO, 0, &algorithm));
    CHECK(algorithm == CR_ALGORITHM_RCSP);

    // The cheapest route that fits in the tank: cost 10, fuel 7, edges 0 and 2.
    cr_solution* solution = nullptr;
    CHECK_OK(cr_network_solve(network, 0, 5, CR_ALGORITHM_AUTO, 0, 0.0, 1, &solution));
    int32_t status = -1;
    double cost = 0;
    CHECK_OK(cr_solution_status(solution, 0, &status));
    CHECK_OK(cr_solution_cost(solution, 0, &cost));
    CHECK(status == CR_STATUS_OPTIMAL && cost == 10.0);
    const uint32_t* edges = nullptr;
    size_t len = 0;
    CHECK_OK(cr_solution_edges(solution, 0, &edges, &len));
    CHECK(len == 2 && edges[0] == 0 && edges[1] == 2);
    const double* resources = nullptr;
    CHECK_OK(cr_solution_resources(solution, 0, &resources, &len));
    CHECK(len == 1 && resources[0] == 7.0);
    cr_solve_stats stats{};
    CHECK_OK(cr_solution_stats(solution, 0, &stats));
    CHECK(stats.labels_created > 0);
    cr_solution_free(solution);

    // Ignoring the tank: cost 6, fuel 11.
    CHECK(cr_network_solve(network, 0, 5, CR_ALGORITHM_DAG, 0, 0.0, 1, &solution) ==
          CR_ERR_INVALID_ARGUMENT);
    CHECK(std::strlen(cr_last_error()) > 0);
    CHECK_OK(cr_network_solve(network, 0, 5, CR_ALGORITHM_DAG, 1, 0.0, 1, &solution));
    CHECK_OK(cr_solution_cost(solution, 0, &cost));
    CHECK_OK(cr_solution_resources(solution, 0, &resources, &len));
    CHECK(cost == 6.0 && resources[0] == 11.0);
    cr_solution_free(solution);

    // K best on the DAG: 6 (edges 1, 3) then 10 (edges 0, 2).
    CHECK_OK(cr_network_solve(network, 0, 5, CR_ALGORITHM_DAG, 1, 0.0, 3, &solution));
    size_t count = 0;
    CHECK_OK(cr_solution_count(solution, &count));
    CHECK(count == 2);
    CHECK_OK(cr_solution_cost(solution, 1, &cost));
    CHECK(cost == 10.0);
    cr_solution_free(solution);
    CHECK(cr_network_solve(network, 0, 5, CR_ALGORITHM_RCSP, 0, 0.0, 2, &solution) ==
          CR_ERR_NOT_IMPLEMENTED);

    // Nothing leads back from day 3.
    CHECK_OK(cr_network_solve(network, 5, 0, CR_ALGORITHM_AUTO, 0, 0.0, 1, &solution));
    CHECK_OK(cr_solution_status(solution, 0, &status));
    CHECK(status == CR_STATUS_INFEASIBLE || status == CR_STATUS_UNREACHABLE);
    cr_solution_free(solution);
    CHECK(cr_network_solve(network, 0, 6, CR_ALGORITHM_AUTO, 0, 0.0, 1, &solution) ==
          CR_ERR_INVALID_ARGUMENT);

    // New costs on the same topology.
    const double doubled[] = {2, 10, 18, 2};
    cr_network* other = nullptr;
    CHECK_OK(cr_network_with_costs(network, doubled, 4, &other));
    CHECK_OK(cr_network_solve(other, 0, 5, CR_ALGORITHM_AUTO, 0, 0.0, 1, &solution));
    CHECK_OK(cr_solution_cost(solution, 0, &cost));
    CHECK(cost == 20.0);
    cr_solution_free(solution);
    cr_network_free(other);
    cr_network_free(network);
}

void test_readme_pricing() {
    cr_network* network = readme_network();
    // One master row: arrive at B on day 3. Edges 2 and 3 do that.
    const int64_t colptr[] = {0, 0, 0, 1, 2};
    const int64_t rowval[] = {0, 0};
    const double nzval[] = {1, 1};
    cr_engine* engine = nullptr;
    CHECK_OK(cr_engine_create(network, 0, 5, CR_ALGORITHM_AUTO, 0, 1, 4, colptr, rowval, nzval,
                              2, 0.0, nullptr, nullptr, 0, 0.0, &engine));

    const double duals[] = {12.0};
    double reduced[4];
    CHECK_OK(cr_engine_reduced_costs(engine, duals, 1, reduced, 4));
    CHECK(reduced[0] == 1 && reduced[1] == 5 && reduced[2] == -3 && reduced[3] == -11);

    cr_pricing_result* result = nullptr;
    CHECK_OK(cr_engine_solve(engine, duals, 1, 1, 1, 1e-9, &result));
    size_t count = 0;
    double best = 0;
    CHECK_OK(cr_pricing_result_num_columns(result, &count));
    CHECK_OK(cr_pricing_result_best_reduced_cost(result, &best));
    CHECK(count == 1 && best == -2.0);
    const uint32_t* edges = nullptr;
    size_t num_edges = 0, num_resources = 0, num_coefs = 0;
    double original = 0, reduced_cost = 0;
    const double* resources = nullptr;
    const int64_t* coef_row = nullptr;
    const double* coef_value = nullptr;
    CHECK_OK(cr_pricing_result_column(result, 0, &edges, &num_edges, &original, &reduced_cost,
                                      &resources, &num_resources, &coef_row, &coef_value,
                                      &num_coefs));
    CHECK(original == 10.0 && reduced_cost == -2.0 && num_edges == 2);
    CHECK(num_coefs == 1 && coef_row[0] == 0 && coef_value[0] == 1.0);
    CHECK(num_resources == 1 && resources[0] == 7.0);
    cr_pricing_result_free(result);

    // Nothing prices out, proven: best reduced cost 6.
    const double low[] = {4.0};
    CHECK_OK(cr_engine_solve(engine, low, 1, 1, 1, 1e-9, &result));
    CHECK_OK(cr_pricing_result_num_columns(result, &count));
    CHECK_OK(cr_pricing_result_best_reduced_cost(result, &best));
    CHECK(count == 0 && best == 6.0);
    cr_pricing_result_free(result);
    CHECK(cr_engine_solve(engine, low, 0, 1, 1, 1e-9, &result) == CR_ERR_INVALID_ARGUMENT);

    // Batch: two engines, one shared dual vector.
    cr_engine* second = nullptr;
    CHECK_OK(cr_engine_create(network, 0, 5, CR_ALGORITHM_AUTO, 0, 1, 4, colptr, rowval, nzval,
                              2, 40.0, nullptr, nullptr, 0, 0.0, &second));
    cr_engine* engines[] = {engine, second};
    const double* shared[] = {duals};
    const size_t lengths[] = {1};
    cr_pricing_result* results[2] = {nullptr, nullptr};
    CHECK_OK(cr_solve_batch(engines, 2, shared, lengths, 1, 1, 0, 1e-9, 2, results));
    const char* error = nullptr;
    CHECK_OK(cr_pricing_result_error(results[1], &error));
    CHECK(std::string(error).empty());
    CHECK_OK(cr_pricing_result_best_reduced_cost(results[0], &best));
    CHECK(best == -2.0);
    CHECK_OK(cr_pricing_result_best_reduced_cost(results[1], &best));
    CHECK(best == 38.0);
    cr_pricing_result_free(results[0]);
    cr_pricing_result_free(results[1]);

    cr_engine_free(second);
    cr_engine_free(engine);
    cr_network_free(network);
}

void test_errors() {
    // A cycle is found at compile time and reported when solving.
    cr_builder* builder = nullptr;
    CHECK_OK(cr_builder_create(3, &builder));
    const int64_t source[] = {0, 1, 2};
    const int64_t target[] = {1, 2, 0};
    const double cost[] = {1, 1, 1};
    uint32_t first = 0;
    CHECK_OK(cr_builder_add_edges(builder, 3, source, target, cost, 0, nullptr, nullptr, &first));
    cr_network* network = nullptr;
    CHECK_OK(cr_builder_compile(builder, &network));
    int32_t acyclic = 1;
    CHECK_OK(cr_network_is_acyclic(network, &acyclic));
    CHECK(acyclic == 0);
    const uint32_t* cycle = nullptr;
    size_t len = 0;
    CHECK_OK(cr_network_cycle(network, &cycle, &len));
    CHECK(len == 3);
    cr_solution* solution = nullptr;
    CHECK(cr_network_solve(network, 0, 2, CR_ALGORITHM_AUTO, 0, 0.0, 1, &solution) == CR_ERR_CYCLE);
    CHECK(solution == nullptr);
    cr_network_free(network);

    // Undeclared resources and other senses.
    const double fuel[] = {1, 1, 1};
    const char* names[] = {"fuel"};
    const double* columns[] = {fuel};
    CHECK_OK(cr_builder_add_edges(builder, 3, source, target, cost, 1, names, columns, &first));
    CHECK(first == 3);
    CHECK(cr_builder_compile(builder, &network) == CR_ERR_INVALID_ARGUMENT);
    CHECK(std::string(cr_last_error()).find("never declared") != std::string::npos);
    CHECK(cr_builder_add_resource(builder, "fuel", 0.0, 1.0, 0.0, 7) == CR_ERR_NOT_IMPLEMENTED);
    CHECK(cr_builder_add_resource(builder, "fuel", 0.0, 1.0, 2.0, 0) == CR_ERR_INVALID_ARGUMENT);
    CHECK(cr_builder_add_edges(builder, 1, source, target, nullptr, 0, nullptr, nullptr, &first) ==
          CR_ERR_INVALID_ARGUMENT);
    const int64_t bad[] = {5};
    CHECK(cr_builder_add_edges(builder, 1, bad, target, cost, 0, nullptr, nullptr, &first) ==
          CR_ERR_INVALID_ARGUMENT);
    cr_builder_free(builder);
    CHECK(cr_builder_create(0, &builder) == CR_ERR_INVALID_ARGUMENT);
    CHECK(builder == nullptr);
    cr_builder_free(nullptr);
}

// ---- the fleet example of docs/guide/fleet.md --------------------------------

constexpr int kDays = 16;
constexpr int kPorts = 3;  // Dubai, Mumbai, Singapore
int64_t state(int day, int port) { return (day - 1) * kPorts + port; }

int sailing_days(int a, int b) {
    if (a > b) std::swap(a, b);
    if (a == 0 && b == 1) return 3;
    if (a == 0 && b == 2) return 7;
    if (a == 1 && b == 2) return 5;
    return 0;
}

struct FleetNetwork {
    cr_network* network = nullptr;
    std::vector<int64_t> arrivals[kPorts];
};

FleetNetwork fleet_network() {
    std::vector<int64_t> source, target;
    std::vector<double> cost, fuel;
    FleetNetwork out;
    for (int day = 1; day <= kDays; ++day) {
        for (int port = 0; port < kPorts; ++port) {
            if (day + 1 <= kDays) {
                source.push_back(state(day, port));
                target.push_back(state(day + 1, port));
                cost.push_back(1);
                fuel.push_back(0);
            }
            for (int other = 0; other < kPorts; ++other) {
                const int duration = other == port ? 0 : sailing_days(port, other);
                if (duration > 0 && day + duration <= kDays) {
                    out.arrivals[other].push_back(static_cast<int64_t>(source.size()));
                    source.push_back(state(day, port));
                    target.push_back(state(day + duration, other));
                    cost.push_back(10.0 * duration);
                    fuel.push_back(duration);
                }
            }
        }
    }
    cr_builder* builder = nullptr;
    CHECK_OK(cr_builder_create(kDays * kPorts, &builder));
    CHECK_OK(cr_builder_add_resource(builder, "fuel", 0.0, 15.0, 0.0, CR_SENSE_CUMULATIVE));
    const char* names[] = {"fuel"};
    const double* columns[] = {fuel.data()};
    uint32_t first = 0;
    CHECK_OK(cr_builder_add_edges(builder, source.size(), source.data(), target.data(),
                                  cost.data(), 1, names, columns, &first));
    CHECK_OK(cr_builder_compile(builder, &out.network));
    cr_builder_free(builder);
    return out;
}

void test_fleet() {
    FleetNetwork net = fleet_network();
    uint32_t num_edges = 0;
    CHECK_OK(cr_network_num_edges(net.network, &num_edges));
    CHECK(num_edges == 111);

    // Rows: call at Mumbai, call at Singapore, then one row per vessel.
    const size_t num_rows = 5;
    std::vector<std::vector<std::pair<int64_t, double>>> by_edge(num_edges);
    for (int64_t e : net.arrivals[1]) by_edge[e].push_back({0, 1.0});
    for (int64_t e : net.arrivals[2]) by_edge[e].push_back({1, 1.0});
    std::vector<int64_t> colptr{0}, rowval;
    std::vector<double> nzval;
    for (const auto& entries : by_edge) {
        for (const auto& [row, value] : entries) {
            rowval.push_back(row);
            nzval.push_back(value);
        }
        colptr.push_back(static_cast<int64_t>(rowval.size()));
    }

    cr_fleet* fleet = nullptr;
    CHECK(cr_fleet_create(net.network, CR_ALGORITHM_AUTO, 0, num_rows, colptr.data(),
                          rowval.data(), nzval.data(), nzval.size(), 0, nullptr, nullptr, 0, 7, 0,
                          2, 0, 0.0, 1u << 30, &fleet) == CR_ERR_INVALID_ARGUMENT);
    if (!cr_tbb_available()) {
        CHECK(cr_fleet_create(net.network, CR_ALGORITHM_AUTO, 0, num_rows, colptr.data(),
                              rowval.data(), nzval.data(), nzval.size(), 0, nullptr, nullptr, 0,
                              CR_SCHEDULER_TBB, 0, 2, 0, 0.0, 1u << 30,
                              &fleet) == CR_ERR_CONFIGURATION);
    }
    CHECK_OK(cr_fleet_create(net.network, CR_ALGORITHM_AUTO, 0, num_rows, colptr.data(),
                             rowval.data(), nzval.data(), nzval.size(), 0, nullptr, nullptr, 0,
                             CR_SCHEDULER_AUTO, CR_PARTITIONER_AUTO, 2, 0, 0.0, 1u << 30, &fleet));

    // Aurora and Borealis from Dubai, Calypso from Mumbai, which may not call at Singapore.
    const int64_t source[] = {state(1, 0), state(1, 0), state(1, 1)};
    const int64_t target[] = {state(16, 0), state(16, 0), state(16, 1)};
    const double fixed_cost[] = {40, 25, 40};
    const double limits[] = {15, 6, 15};
    const int64_t fixed_ptr[] = {0, 1, 2, 3};
    const int64_t fixed_row[] = {2, 3, 4};
    const double fixed_value[] = {1, 1, 1};
    const std::vector<int64_t>& singapore = net.arrivals[2];
    const int64_t offset_ptr[] = {0, 0, 0, static_cast<int64_t>(singapore.size())};
    const std::vector<double> offset_value(singapore.size(), inf);
    const int64_t coef_ptr[] = {0, 0, 0, 0};
    cr_fleet_vessels vessels{};
    vessels.count = 3;
    vessels.source = source;
    vessels.target = target;
    vessels.fixed_cost = fixed_cost;
    vessels.limits = limits;
    vessels.limits_len = 3;
    vessels.fixed_ptr = fixed_ptr;
    vessels.fixed_row = fixed_row;
    vessels.fixed_value = fixed_value;
    vessels.fixed_len = 3;
    vessels.offset_ptr = offset_ptr;
    vessels.offset_edge = singapore.data();
    vessels.offset_value = offset_value.data();
    vessels.offset_len = singapore.size();
    vessels.coef_ptr = coef_ptr;
    size_t first = 99;
    CHECK_OK(cr_fleet_add_vessels(fleet, &vessels, &first));
    CHECK(first == 0);
    CHECK_OK(cr_fleet_prepare(fleet));
    size_t count = 0;
    CHECK_OK(cr_fleet_num_vessels(fleet, &count));
    CHECK(count == 3);
    uint8_t reachable[3] = {0, 0, 0};
    CHECK_OK(cr_fleet_reachable(fleet, reachable, 3));
    CHECK(reachable[0] == 1 && reachable[1] == 1 && reachable[2] == 1);
    cr_fleet_memory memory{};
    CHECK_OK(cr_fleet_memory_get(fleet, &memory));
    CHECK(memory.vessels > 0 && memory.vessels < 1024);

    const double duals[] = {100.0, 170.0, 0.0, 0.0, 0.0};
    cr_fleet_result* result = nullptr;
    CHECK_OK(cr_fleet_price(fleet, duals, 5, 1, 1, 1e-9, inf, &result));
    const double* best = nullptr;
    size_t len = 0;
    CHECK_OK(cr_fleet_result_best_reduced_cost(result, &best, &len));
    CHECK(len == 3 && best[0] == -80.0 && best[1] == -6.0 && best[2] == -37.0);
    const double* original = nullptr;
    CHECK_OK(cr_fleet_result_original_cost(result, &original, &len));
    CHECK(len == 3 && original[0] == 190.0 && original[1] == 94.0 && original[2] == 163.0);
    // Coefficient matrix [[1 1 2] [1 0 0] [1 0 0] [0 1 0] [0 0 1]] in CSC form.
    const int64_t* coef_ptr_out = nullptr;
    const int64_t* coef_row_out = nullptr;
    const double* coef_value_out = nullptr;
    CHECK_OK(cr_fleet_result_coef_ptr(result, &coef_ptr_out, &len));
    CHECK(len == 4 && coef_ptr_out[1] == 3 && coef_ptr_out[2] == 5 && coef_ptr_out[3] == 7);
    CHECK_OK(cr_fleet_result_coef_row(result, &coef_row_out, &len));
    CHECK_OK(cr_fleet_result_coef_value(result, &coef_value_out, &len));
    const int64_t expected_rows[] = {0, 1, 2, 0, 3, 0, 4};
    const double expected_values[] = {1, 1, 1, 1, 1, 2, 1};
    for (size_t j = 0; j < 7 && len == 7; ++j) {
        CHECK(coef_row_out[j] == expected_rows[j] && coef_value_out[j] == expected_values[j]);
    }
    const double* resources = nullptr;
    CHECK_OK(cr_fleet_result_resources(result, &resources, &len));
    CHECK(len == 3 && resources[0] == 15.0 && resources[1] == 6.0 && resources[2] == 12.0);
    cr_fleet_result_info info{};
    CHECK_OK(cr_fleet_result_info_get(result, &info));
    CHECK(info.num_interrupted == 0 && info.num_failed == 0 && info.cancelled == 0);
    const char* error = nullptr;
    CHECK_OK(cr_fleet_result_error(result, 0, &error));
    CHECK(std::string(error).empty());
    cr_fleet_result_free(result);

    // The duals that prove convergence.
    const double final_duals[] = {100.0, 170.0, -80.0, -6.0, -37.0};
    CHECK_OK(cr_fleet_price(fleet, final_duals, 5, 1, 1, 1e-9, inf, &result));
    CHECK_OK(cr_fleet_result_best_reduced_cost(result, &best, &len));
    CHECK(best[0] == 0.0 && best[1] == 0.0 && best[2] == 0.0);
    CHECK_OK(cr_fleet_result_reduced_cost(result, &best, &len));
    CHECK(len == 0);
    cr_fleet_result_free(result);

    // A time limit of zero interrupts every vessel.
    CHECK_OK(cr_fleet_solve(fleet, 1, 1, 1e-9, 0.0, &result));
    CHECK_OK(cr_fleet_result_info_get(result, &info));
    CHECK(info.num_interrupted == 3 && info.timed_out == 1);
    const int8_t* statuses = nullptr;
    CHECK_OK(cr_fleet_result_status(result, &statuses, &len));
    CHECK(len == 3 && statuses[0] == CR_STATUS_INTERRUPTED);
    CHECK_OK(cr_fleet_result_best_reduced_cost(result, &best, &len));
    CHECK(std::isnan(best[0]));
    cr_fleet_result_free(result);
    CHECK_OK(cr_fleet_cancel(fleet));

    // price_vessel with the reduced costs the fleet itself uses.
    std::vector<double> reduced(num_edges);
    const double* edge_cost = nullptr;
    CHECK_OK(cr_network_edge_cost(net.network, &edge_cost, &len));
    for (uint32_t e = 0; e < num_edges; ++e) {
        reduced[e] = edge_cost[e];
        for (int64_t j = colptr[e]; j < colptr[e + 1]; ++j) reduced[e] -= nzval[j] * duals[rowval[j]];
    }
    CHECK_OK(cr_fleet_update_duals(fleet, duals, 5));
    cr_vessel_price_options options{1e-9, inf, 1, 1, 0, 0};
    for (size_t v = 0; v < 3; ++v) {
        const double expected[] = {-80.0, -6.0, -37.0};
        cr_vessel_result* vessel = nullptr;
        CHECK_OK(cr_fleet_price_vessel(fleet, v, reduced.data(), num_edges, nullptr, 0, &options,
                                       &vessel));
        int32_t status = -1, exact = 0;
        double best_reduced = 0, lower = 0;
        CHECK_OK(cr_vessel_result_summary(vessel, &status, &exact, &best_reduced, &lower, nullptr));
        CHECK(status == CR_STATUS_OPTIMAL && exact == 1);
        CHECK(best_reduced == expected[v] && lower == expected[v]);
        const double* vessel_original = nullptr;
        CHECK_OK(cr_vessel_result_original_cost(vessel, &vessel_original, &len));
        CHECK(len == 1 && vessel_original[0] == (v == 0 ? 190.0 : v == 1 ? 94.0 : 163.0));
        const int64_t* vessel_edge_ptr = nullptr;
        CHECK_OK(cr_vessel_result_edge_ptr(vessel, &vessel_edge_ptr, &len));
        CHECK(len == 2 && vessel_edge_ptr[0] == 0 && vessel_edge_ptr[1] > 0);
        const int64_t* vessel_coef_ptr = nullptr;
        CHECK_OK(cr_vessel_result_coef_ptr(vessel, &vessel_coef_ptr, &len));
        CHECK(len == 2 && vessel_coef_ptr[1] > 0);
        cr_vessel_result_free(vessel);
    }
    // Without the fixed terms, Aurora's route costs 150 and reduces to -120.
    options.exclude_fixed = 1;
    cr_vessel_result* vessel = nullptr;
    CHECK_OK(cr_fleet_price_vessel(fleet, 0, reduced.data(), num_edges, nullptr, 0, &options,
                                   &vessel));
    double best_reduced = 0, lower = 0;
    int32_t status = -1, exact = 0;
    CHECK_OK(cr_vessel_result_summary(vessel, &status, &exact, &best_reduced, &lower, nullptr));
    CHECK(best_reduced == -120.0 && lower == -120.0);
    const double* vessel_original = nullptr;
    CHECK_OK(cr_vessel_result_original_cost(vessel, &vessel_original, &len));
    CHECK(len == 1 && vessel_original[0] == 150.0);
    CHECK_OK(cr_vessel_result_coef_row(vessel, &coef_row_out, &len));
    CHECK(len == 2);  // Mumbai and Singapore, no convexity row
    cr_vessel_result_free(vessel);

    // Interrupted before it starts: no answer, but a valid lower bound.
    options.time_limit = 0.0;
    CHECK_OK(cr_fleet_price_vessel(fleet, 0, reduced.data(), num_edges, nullptr, 0, &options,
                                   &vessel));
    CHECK_OK(cr_vessel_result_summary(vessel, &status, &exact, &best_reduced, &lower, nullptr));
    CHECK(status == CR_STATUS_INTERRUPTED && exact == 0 && std::isnan(best_reduced));
    CHECK(lower <= -120.0);
    CHECK_OK(cr_vessel_result_reduced_cost(vessel, &best, &len));
    CHECK(len == 0);
    cr_vessel_result_free(vessel);

    // Forbidding the Singapore calls for this call only gives Borealis' answer shape.
    options.time_limit = inf;
    CHECK_OK(cr_fleet_price_vessel(fleet, 0, reduced.data(), num_edges, singapore.data(),
                                   singapore.size(), &options, &vessel));
    CHECK_OK(cr_vessel_result_summary(vessel, &status, &exact, &best_reduced, &lower, nullptr));
    CHECK(status == CR_STATUS_OPTIMAL && best_reduced > -120.0);
    cr_vessel_result_free(vessel);
    const int64_t out_of_range[] = {static_cast<int64_t>(num_edges)};
    CHECK(cr_fleet_price_vessel(fleet, 0, reduced.data(), num_edges, out_of_range, 1, &options,
                                &vessel) == CR_ERR_INVALID_ARGUMENT);
    CHECK(cr_fleet_price_vessel(fleet, 3, reduced.data(), num_edges, nullptr, 0, &options,
                                &vessel) == CR_ERR_INVALID_ARGUMENT);
    CHECK(cr_fleet_price_vessel(fleet, 0, reduced.data(), num_edges - 1, nullptr, 0, &options,
                                &vessel) == CR_ERR_INVALID_ARGUMENT);
    options.max_paths = 2;
    CHECK(cr_fleet_price_vessel(fleet, 0, reduced.data(), num_edges, nullptr, 0, &options,
                                &vessel) == CR_ERR_NOT_IMPLEMENTED);

    // A failing vessel is reported per vessel, the others are priced.
    CHECK_OK(cr_fleet_debug_fail_vessel(fleet, 1));
    CHECK_OK(cr_fleet_price(fleet, duals, 5, 1, 1, 1e-9, inf, &result));
    CHECK_OK(cr_fleet_result_error(result, 1, &error));
    CHECK(std::string(error).find("injected") != std::string::npos);
    CHECK_OK(cr_fleet_result_info_get(result, &info));
    CHECK(info.num_failed == 1);
    cr_fleet_result_free(result);
    CHECK_OK(cr_fleet_debug_fail_vessel(fleet, -1));

    cr_fleet_free(fleet);
    cr_network_free(net.network);
}

}  // namespace

int main() {
    test_library();
    test_readme_solve();
    test_readme_pricing();
    test_errors();
    test_fleet();
    if (failures == 0) {
        std::printf("all C ABI tests passed\n");
        return EXIT_SUCCESS;
    }
    std::fprintf(stderr, "%d C ABI check(s) failed\n", failures);
    return EXIT_FAILURE;
}
