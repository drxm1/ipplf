/** @file Batch.cpp
 * @brief Run the specified cases in a single MPI session. One output file per rank.
 */
#include <cstring>
#include <filesystem>
#include <iostream>

#include "experiments/interface_rules/Receivers.h"

namespace chdr::twocolor {
    extern bool counting;
    extern std::uint64_t messages, payload;
    extern double communication;
    void clearStaging();

    /// Peak live view bytes in the execution memory space. Excludes the driver context.
    std::int64_t live = 0, peak = 0;
    void memoryCounters() {
        using Space = Kokkos::DefaultExecutionSpace::memory_space;
        Kokkos::Tools::Experimental::set_allocate_data_callback(
            [](Kokkos_Profiling_SpaceHandle space, const char*, const void*, uint64_t bytes) {
                if (!std::strcmp(space.name, Space::name())) {
                    live += bytes;
                    peak = std::max(peak, live);
                }
            });
        Kokkos::Tools::Experimental::set_deallocate_data_callback(
            [](Kokkos_Profiling_SpaceHandle space, const char*, const void*, uint64_t bytes) {
                if (!std::strcmp(space.name, Space::name()))
                    live -= bytes;
            });
    }

    /// The control takes exactly the original constructor and update.
    std::unique_ptr<Solver> stockSolver(ChDRFieldContainer& fields, const Rows& rows) {
        const auto& slab = rows.box;
        std::vector<double> values;
        for (int i = slab.begin() - slab.area(); i < slab.end() + slab.area(); ++i)
            values.push_back(rows.cells[i].center);
        StockInput input{upload(values), slab.first, slab.nx,
                         slab.ny,        slab.nz,    int(fields.getFL().getDomain()[0].length())};
        material::MaterialOwner owner(fields.getMesh(), fields.getFL(), input);
        using namespace solver;
        return std::make_unique<Solver>(fields.getJ(), fields.getE(), fields.getB(),
                                        EBReconstructionConvention::R2,
                                        SpatialDiscretization::Staggered, owner,
                                        FormulationParameters{MaterialFormulation::O1VS, 1.});
    }

    /// Keep geometry reconstruction out of the disabled path.
    std::vector<CellFactors> prepare(const Grid& grid, const Slab& slab, const Json& input,
                                     bool enabled) {
        Medium epsilon(input);
        if (enabled)
            return makeFactors(grid, slab.start(), slab.shape(), epsilon);
        std::vector<CellFactors> cells(slab.size());
        for (int i = 0; i < slab.size(); ++i)
            cells[i].center = epsilon(grid.center(
                {i / slab.area() + slab.first - Slab::PAD, i / slab.nz % slab.ny, i % slab.nz}));
        return cells;
    }

    Method select(const std::string& name, const Slab& slab, const std::vector<CellFactors>& cells,
                  bool expectBody, Json& result) {
        int cuts = 0, flags = 0, interior = 0;
        for (int i = slab.begin(); i < slab.end(); ++i) {
            const auto& f = cells[i];
            cuts += f.cut;
            flags += f.flagged;
            interior += f.center > 1 && !f.cut && !f.flagged;
            if (!(std::isfinite(f.center) && f.center >= 1 && f.eigen > 0
                  && std::isfinite(f.eigen)))
                throw std::runtime_error("Invalid coefficient");
            if (name != "stock")
                for (int d = 0; d < 3; ++d)
                    if (!(f.base[d] >= 1 - 1.e-12 && f.projected[d] >= 1 - 1.e-12
                          && std::isfinite(f.base[d]) && std::isfinite(f.projected[d])))
                        throw std::runtime_error("Invalid diagonal");
        }
        if (expectBody && maximum(interior) == 0)
            throw std::runtime_error("No resolved dielectric interior");
        result["cuts"]    = cuts;
        result["flagged"] = flags;
        if (name == "stock" || !maximum(cuts))
            return Method::Harmonic;
        if (name == "projected")
            return Method::Projected;
        if (name == "symmetric" || name == "original")
            return Method::Symmetric;
        throw std::invalid_argument("Unknown material law");
    }

    /// Optional small-mesh audit. Rows are local to the slab including the setup halo.
    void dump(const Certificate& test, Json& result) {
        const auto& box = test.rows.box;
        for (int i = box.begin(); i < box.end(); ++i) {
            const auto& f = test.rows.cells[i];
            result["factors"].push_back({f.center, f.base, f.direction, f.eigen, test.chi[i]});
            for (int j = 0; j < 3; ++j) {
                int id = 3 * i + j;
                if (test.rows.active(id))
                    for (auto [col, value] : test.rows.row(id))
                        result["rows"].push_back({id, col, value.direct, value.inverse});
            }
        }
    }

    /// Retain the operator used for diagnostics through the last record.
    struct Run {
        std::unique_ptr<Solver> solver;
        std::unique_ptr<TwoColorUpdate> diagnostic;
        TwoColorUpdate* op = nullptr;
        Json result;

        void setup(ChDRFieldContainer& fields, const Grid& grid, const Slab& slab,
                   const Json& input, const std::string& method, const Json& job) {
            const double start         = MPI_Wtime();
            auto cells                 = prepare(grid, slab, input, method != "stock");
            Method law                 = select(method, slab, cells, input.at("eps") > 1., result);
            result["sampling_seconds"] = MPI_Wtime() - start;
            Certificate test({slab, cells, law}, grid.spacing_m);
            if (law != Method::Harmonic) {
                test.assemble(method != "original");
                test.boundTransverse();
            } else {
                for (int i = 0; i < slab.size(); ++i)
                    test.chi[i] = cells[i].center * cells[i].center;
            }
            result["certificate_seconds"] =
                MPI_Wtime() - start - result.at("sampling_seconds").get<double>();
            result["scalar"]         = test.scalar;
            result["transverse"]     = test.transverse;
            result["alpha_max"]      = test.largestAlpha;
            result["vacuum"]         = 2 / std::sqrt(test.kappa2);
            result["stock_dispatch"] = law == Method::Harmonic;
            if (job.value("dump", false))
                dump(test, result);
            if (law != Method::Harmonic || job.value("check", 0)) {
                diagnostic       = std::make_unique<TwoColorUpdate>(fields.getJ(), test);
                op               = diagnostic.get();
                result["blocks"] = op->blockCount();
            }
            if (law == Method::Harmonic)
                solver = stockSolver(fields, test.rows);
            else
                solver = std::make_unique<Solver>(fields.getJ(), fields.getE(), fields.getB(),
                                                  std::move(diagnostic));
            solver->initialize();
            const double bound = solver->maxStableTimeStep();
            const double dt    = job.value("dt", .99 * bound);
            if (!(dt > 0 && dt <= .99 * bound && std::isfinite(dt)))
                throw std::invalid_argument("Step exceeds the certified safety margin");
            solver->setSafetyFactor(dt / bound);
            result["dt"]    = solver->getDt();
            result["limit"] = bound;
        }

        void advance(const Json& input, const Grid& grid, const Slab& slab, const Json& job,
                     double start) {
            const int steps = job.value(
                "steps", int(std::ceil(input.at("duration").get<double>() / solver->getDt())));
            const int check = job.value("check", 0);
            Drive drive(input, grid, slab);
            std::vector<Receiver> probes;
            for (const auto& r : input.at("receivers"))
                probes.emplace_back(r, grid, slab, steps);
            Kokkos::View<double*> residuals("Constraint maxima", 4);
            Kokkos::fence();
            result["setup_seconds"] = MPI_Wtime() - start;
            MPI_Barrier(MPI_COMM_WORLD);
            const double t0 = MPI_Wtime();
            double solve = 0, diagnostics = 0;
            payload = messages = 0;
            communication      = 0;
            for (int m = 0; m < steps; ++m) {
                drive.write(*solver);
                Kokkos::fence();
                const double before = MPI_Wtime();
                counting            = true;
                solver->solve();
                counting = false;
                Kokkos::fence();
                solve += MPI_Wtime() - before;
                for (auto& r : probes)
                    r.record(solver->electricField(), m);
                if (check > 0 && ((m + 1) % check == 0 || m == steps - 1)) {
                    Kokkos::fence();
                    double t = MPI_Wtime();
                    op->constraints(*solver, residuals);
                    Kokkos::fence();
                    diagnostics += MPI_Wtime() - t;
                }
            }
            Kokkos::fence();
            result["loop_seconds"]       = MPI_Wtime() - t0;
            result["diagnostic_seconds"] = diagnostics;
            result["solve_seconds"]      = solve;
            result["sent_bytes"]         = payload;
            result["messages"]           = messages;
            result["mpi_seconds"]        = communication;
            result["steps"]              = steps;
            result["peak_view_bytes"]    = peak;
            for (auto& r : probes)
                r.save(result);
            if (check) {
                auto values = Kokkos::create_mirror_view_and_copy(Kokkos::HostSpace(), residuals);
                result["maxima"] = {values(0), values(1), values(2), values(3)};
            }
            result["hashes"] = {fingerprint<4>(solver->A_n, slab),
                                fingerprint<4>(solver->A_nm1, slab),
                                fingerprint<3>(solver->electricField(), slab),
                                fingerprint<3>(solver->magneticField(), slab)};
        }
    };

    void run(const Json& job) {
        const std::string file = job.at("case");
        const Json input       = Json::parse(std::ifstream(file));
        auto grid              = gridOf(input);
        const double start     = MPI_Wtime();
        peak                   = live;
        auto fields = solver::makeBoxFieldContainer(grid.shape_m, input.at("box").get<Point>());
        initializeFieldStorage(fields);
        auto slab = localSlab(fields.getFL());
        Run run;
        run.setup(fields, grid, slab, input, job.at("method"), job);
        run.advance(input, grid, slab, job, start);
        auto& result      = run.result;
        result["name"]    = input.at("name");
        result["method"]  = job.at("method");
        result["backend"] = Kokkos::DefaultExecutionSpace::name();
#ifdef KOKKOS_ENABLE_CUDA
        char id[32]{};
        int device;
        if (cudaGetDevice(&device) != cudaSuccess
            || cudaDeviceGetPCIBusId(id, sizeof(id), device) != cudaSuccess)
            throw std::runtime_error("Cannot identify the active GPU");
        result["pci_bus"] = id;
#endif
        result["rank"]           = ippl::Comm->rank();
        result["ranks"]          = ippl::Comm->size();
        result["slab"]           = {slab.first, slab.nx, slab.ny, slab.nz};
        const std::string prefix = job.at("output");
        std::ofstream out(prefix + "." + std::to_string(ippl::Comm->rank()) + ".json");
        out << result.dump() << '\n';
        out.close();
        if (!out)
            throw std::runtime_error("Cannot save receiver file");
        if (!ippl::Comm->rank())
            std::cout << prefix << " " << result["loop_seconds"] << " s" << std::endl;
    }
}  // namespace chdr::twocolor

int main(int argc, char** argv) {
    ippl::initialize(argc, argv);
    try {
        if (argc != 2)
            throw std::invalid_argument("Expected a JSON job list");
        chdr::twocolor::memoryCounters();
        for (const auto& job : chdr::twocolor::Json::parse(std::ifstream(argv[1])))
            chdr::twocolor::run(job);
        chdr::twocolor::clearStaging();
    } catch (const IpplException& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    } catch (const std::exception& e) {
        std::cerr << e.what() << '\n';
        MPI_Abort(MPI_COMM_WORLD, 1);
    }
    ippl::finalize();
}
