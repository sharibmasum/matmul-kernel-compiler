#include "compiler/passes/pass_manager.hpp"

#include <exception>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <sstream>

#include "compiler/ir/printer.hpp"
#include "compiler/ir/verifier.hpp"

namespace mkc::passes {

namespace {

std::string format_dump_filename(int index, const std::string& stage_name) {
    std::ostringstream oss;
    oss << std::setw(2) << std::setfill('0') << index << "_" << stage_name << ".ir";
    return oss.str();
}

std::string join_errors(const std::string& header, const std::vector<std::string>& errors) {
    std::ostringstream oss;
    oss << header;
    for (const auto& e : errors) {
        oss << "\n  - " << e;
    }
    return oss.str();
}

bool write_dump_file(const std::filesystem::path& path,
                     const std::string& content,
                     std::string& err_out) {
    std::ofstream ofs(path, std::ios::out | std::ios::trunc);
    if (!ofs) {
        err_out = "Failed to open IR dump file '" + path.string() + "'";
        return false;
    }
    ofs << content;
    if (!ofs.good()) {
        err_out = "Failed while writing IR dump file '" + path.string() + "'";
        return false;
    }
    return true;
}

}  // namespace

void PassManager::add_pass(std::unique_ptr<Pass> pass) {
    if (pass) {
        passes_.push_back(std::move(pass));
    }
}

PassRunResult PassManager::run(ir::KernelIR& kernel,
                               const Schedule& schedule,
                               const PassManagerOptions& opts) const {
    PassRunResult result;

    // 1. Validate stop_after target before mutating IR.
    if (!opts.stop_after.empty() && opts.stop_after != "initial") {
        bool found = false;
        for (const auto& p : passes_) {
            if (p->name() == opts.stop_after) {
                found = true;
                break;
            }
        }
        if (!found) {
            result.ok = false;
            result.error = "Unknown stop_after pass '" + opts.stop_after + "'";
            return result;
        }
    }

    // 2. Run pre-pass schedule legality checker.
    if (opts.check_legality) {
        LegalityResult leg = check_schedule_legality(schedule, kernel, opts.limits);
        if (!leg.ok) {
            result.ok = false;
            result.error = join_errors("Schedule legality check failed:", leg.errors);
            return result;
        }
    }

    // 3. Verify initial IR.
    if (opts.verify_each) {
        ir::VerifyResult ver = ir::verify_ir(kernel);
        if (!ver.ok) {
            result.ok = false;
            result.error = join_errors("Initial IR verification failed:", ver.errors);
            return result;
        }
    }

    // 4. Prepare dump directory if requested.
    std::filesystem::path dump_root;
    if (!opts.dump_dir.empty()) {
        dump_root = std::filesystem::path(opts.dump_dir);
        std::error_code ec;
        std::filesystem::create_directories(dump_root, ec);
        if (ec) {
            result.ok = false;
            result.error = "Failed to create dump directory '" + opts.dump_dir + "': " +
                           ec.message();
            return result;
        }
    }

    auto record_dump = [&](int index, const std::string& stage_name) -> bool {
        PassDumpRecord rec;
        rec.index = index;
        rec.stage_name = stage_name;
        rec.filename = format_dump_filename(index, stage_name);
        rec.ir_text = ir::dump_ir(kernel);
        if (!opts.dump_dir.empty()) {
            std::string write_err;
            if (!write_dump_file(dump_root / rec.filename, rec.ir_text, write_err)) {
                result.ok = false;
                result.error = std::move(write_err);
                return false;
            }
        }
        result.dumps.push_back(std::move(rec));
        return true;
    };

    if (!record_dump(0, "initial")) {
        return result;
    }
    if (opts.stop_after == "initial") {
        return result;
    }

    // 5. Execute passes sequentially with verify + dump after each pass.
    int stage_idx = 1;
    for (const auto& pass : passes_) {
        const std::string pname = pass->name();
        try {
            pass->run(kernel, schedule);
        } catch (const std::exception& ex) {
            result.ok = false;
            result.error = "Pass '" + pname + "' failed: " + ex.what();
            return result;
        }

        if (opts.verify_each) {
            ir::VerifyResult ver = ir::verify_ir(kernel);
            if (!ver.ok) {
                result.ok = false;
                result.error =
                    join_errors("IR verification failed after pass '" + pname + "':", ver.errors);
                return result;
            }
        }

        if (!record_dump(stage_idx, pname)) {
            return result;
        }

        if (!opts.stop_after.empty() && pname == opts.stop_after) {
            break;
        }
        ++stage_idx;
    }

    return result;
}

}  // namespace mkc::passes
