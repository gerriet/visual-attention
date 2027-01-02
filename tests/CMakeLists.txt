# Test suite: characterization (golden map) tests in C++ via Catch2, plus
# behavioral scanpath tests that exercise the CLI + interchange format and
# compare with the Python evaluation layer.

find_package(Catch2 3 QUIET)
if(NOT Catch2_FOUND)
    include(FetchContent)
    FetchContent_Declare(
        Catch2
        URL https://github.com/catchorg/Catch2/archive/refs/tags/v3.5.4.tar.gz
        DOWNLOAD_EXTRACT_TIMESTAMP TRUE
    )
    FetchContent_MakeAvailable(Catch2)
endif()

add_executable(characterization_tests test_characterization.cpp test_config.cpp test_selection.cpp test_stereo_onset.cpp test_system.cpp test_processors.cpp test_alt_features.cpp test_kalman_mot.cpp test_normalization.cpp test_recognition.cpp test_priority.cpp test_top_down_weights.cpp test_face_feature.cpp test_thesis_features.cpp test_visualizer.cpp test_fixed_scale.cpp test_h2_controls.cpp test_provenance.cpp test_belief.cpp)
target_link_libraries(characterization_tests PRIVATE attention_core Catch2::Catch2WithMain)
target_compile_definitions(characterization_tests PRIVATE
    ATTENTION_SOURCE_DIR="${CMAKE_SOURCE_DIR}")

add_test(NAME characterization COMMAND characterization_tests)

# CLI contract: every binary answers --help with a usage synopsis, and the
# main CLI rejects unknown flags instead of treating them as an image path.
# Field dynamics harness (replication dossier): one fast experiment end to end
add_test(NAME field_dynamics_smoke COMMAND field_dynamics --params esab2 convergence memory)
set_tests_properties(field_dynamics_smoke PROPERTIES PASS_REGULAR_EXPRESSION "cycles_to_stable")

# The dissertation's world-model experiment (dossier finding 22): one tiny
# condition, both models, valid JSON with both scores
add_test(NAME world_model_smoke COMMAND world_model --runs 2 --static 1 --dynamic 1 --frames 12)
set_tests_properties(world_model_smoke PROPERTIES PASS_REGULAR_EXPRESSION "\"two_stage\": \\[")

foreach(bin attention pipeline_test debug_color field_dynamics world_model bench_pipeline)
    add_test(NAME help_${bin} COMMAND ${bin} --help)
    set_tests_properties(help_${bin} PROPERTIES PASS_REGULAR_EXPRESSION "Usage")
endforeach()
add_test(NAME unknown_flag_rejected COMMAND attention --no-such-flag)
set_tests_properties(unknown_flag_rejected PROPERTIES
    WILL_FAIL TRUE)

# Every mode reads the config it is given and rejects what it does not know:
# --batch ignored --config, --live dropped attention_system:, --sequence
# switched onset on against the config, and stray flags passed silently.
add_test(NAME batch_uses_config
    COMMAND attention --batch ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq
            --config ${CMAKE_SOURCE_DIR}/configs/modern.yaml --output ${CMAKE_BINARY_DIR}/batch_config
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(batch_uses_config PROPERTIES PASS_REGULAR_EXPRESSION "Feature 'color-munsell'")
add_test(NAME sequence_honours_disabled_onset
    COMMAND attention --sequence ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq
            --config ${CMAKE_SOURCE_DIR}/tests/configs/no_onset.yaml --output ${CMAKE_BINARY_DIR}/sequence_no_onset
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(sequence_honours_disabled_onset PROPERTIES
    PASS_REGULAR_EXPRESSION "Sequence processing complete .3 frames." FAIL_REGULAR_EXPRESSION "Feature 'onset'")
add_test(NAME live_reads_attention_system
    COMMAND attention --live ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq --no-display --frames 1
            --config ${CMAKE_SOURCE_DIR}/tests/configs/bad_second_stage.yaml --output ${CMAKE_BINARY_DIR}/live_bad
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(live_reads_attention_system PROPERTIES PASS_REGULAR_EXPRESSION "unknown key 'segmnt_fraction'")
# `selection: random` is consumed by the single-image/batch/sequence paths only;
# under --attend/--live the behavior picks the focus, so the key would be inert.
foreach(mode attend live)
    add_test(NAME random_selection_refused_${mode}
        COMMAND attention --${mode} ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq --no-display --frames 1
                --config ${CMAKE_SOURCE_DIR}/configs/control_random_roi.yaml
                --output ${CMAKE_BINARY_DIR}/random_refused_${mode}
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(random_selection_refused_${mode} PROPERTIES
        PASS_REGULAR_EXPRESSION "selection: random' cannot take effect"
        FAIL_REGULAR_EXPRESSION "Attend complete|Live complete")
endforeach()
# An external object source without a mask directory fails loudly, naming the key.
add_test(NAME external_source_needs_masks
    COMMAND attention --attend ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq --frames 1
            --config ${CMAKE_SOURCE_DIR}/tests/configs/external_without_masks.yaml --output ${CMAKE_BINARY_DIR}/external_bad
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(external_source_needs_masks PROPERTIES PASS_REGULAR_EXPRESSION "external_masks")
foreach(mode batch sequence attend live)
    add_test(NAME unknown_flag_rejected_${mode}
        COMMAND attention --${mode} ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq --no-such-flag)
    set_tests_properties(unknown_flag_rejected_${mode} PROPERTIES PASS_REGULAR_EXPRESSION "--no-such-flag")
endforeach()
# A run describes itself, and a profile is held to its mode. These three need
# no Python; eval/tests/test_cli_provenance.py (in eval_unit) checks the rest.
add_test(NAME version_names_the_build COMMAND attention --version)
set_tests_properties(version_names_the_build PROPERTIES
    PASS_REGULAR_EXPRESSION "\"revision\": \"([0-9a-f]+|unknown)\"")
add_test(NAME print_config_attend
    COMMAND attention --attend /no/such/stream --config ${CMAKE_SOURCE_DIR}/configs/attend.yaml --print-config)
set_tests_properties(print_config_attend PROPERTIES PASS_REGULAR_EXPRESSION "  behavior: exploration")
add_test(NAME inert_keys_refused_attend
    COMMAND attention --attend ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq --no-save-frames
            --config ${CMAKE_SOURCE_DIR}/configs/modern.yaml)
set_tests_properties(inert_keys_refused_attend PROPERTIES PASS_REGULAR_EXPRESSION "have no effect under --attend")
add_test(NAME unknown_flag_rejected_image
    COMMAND attention ${CMAKE_SOURCE_DIR}/data/test_images/inputc.png --no-display --no-such-flag)
set_tests_properties(unknown_flag_rejected_image PROPERTIES PASS_REGULAR_EXPRESSION "--no-such-flag")

# M8 live demonstrator, headless: annotated frames + object-file plugins over
# the synthetic motion sequence ("Live complete" prints only after the loop).
add_test(NAME live_headless_smoke
    COMMAND attention --live ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq
            --no-display --frames 3 --output ${CMAKE_BINARY_DIR}/live_smoke
            --processors roi-probe,region-descriptor
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(live_headless_smoke PROPERTIES
    PASS_REGULAR_EXPRESSION "Live complete: 3 frames")

# M9 alternative saliency features: the config-driven plug-in path runs the
# non-thesis operators (spectral-residual, phase-spectrum, frequency-tuned,
# image-signature, boolean-map, minimum-barrier) end to end, standalone.
# Guards the registry keys and configs/alternative.yaml.
add_test(NAME alt_features_profile
    COMMAND attention ${CMAKE_SOURCE_DIR}/data/test_images/inputc.png
            --config ${CMAKE_SOURCE_DIR}/configs/alternative.yaml --no-display
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(alt_features_profile PROPERTIES
    PASS_REGULAR_EXPRESSION "Features extracted: 6")

# kalman-mot selection backend (docs/SELECTION_BACKENDS.md): detection + Kalman
# multi-object tracking as an alternative to the neural field, exercised across
# frames of the motion sequence. In --sequence, the stream mode that outputs the
# first stage's peaks: the live path this ran on before selects from object
# files and never read what kalman-mot produced.
add_test(NAME kalman_mot_stream
    COMMAND attention --sequence ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq
            --config ${CMAKE_SOURCE_DIR}/configs/kalman.yaml
            --output ${CMAKE_BINARY_DIR}/kalman_smoke
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(kalman_mot_stream PROPERTIES
    PASS_REGULAR_EXPRESSION "Sequence processing complete")

# ...and that kalman-mot actually emits peaks through the config path (a still,
# deterministic): guards against a regression to silently-empty selection that
# the streaming completion banner above cannot detect.
add_test(NAME kalman_mot_peaks
    COMMAND attention ${CMAKE_SOURCE_DIR}/data/test_images/inputc.png
            --config ${CMAKE_SOURCE_DIR}/configs/kalman.yaml --no-display
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(kalman_mot_peaks PROPERTIES
    PASS_REGULAR_EXPRESSION "Peaks detected: [1-9]")

# normalization selection backend (docs/SELECTION_BACKENDS.md, option D):
# divisive-normalization competition, emitting peaks through the config path.
add_test(NAME normalization_peaks
    COMMAND attention ${CMAKE_SOURCE_DIR}/data/test_images/inputc.png
            --config ${CMAKE_SOURCE_DIR}/configs/normalization.yaml --no-display
    WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
set_tests_properties(normalization_peaks PROPERTIES
    PASS_REGULAR_EXPRESSION "Peaks detected: [1-9]")

# Behavioral tests: run the CLI with --emit-json, then compare the emitted
# scanpath against the golden result with loose tolerances (see V2_ROADMAP.md:
# the replication bar is "mainly equivalent", not exact).
find_package(Python3 COMPONENTS Interpreter)
if(Python3_Interpreter_FOUND)
    # Python entry points answer --help too (CLI contract, CLAUDE.md).
    foreach(script tools/fetch_models.py eval/gated_recognition.py eval/plot_gated_recognition.py eval/plot_h2_controls.py
            eval/priority_search.py eval/coco_search.py eval/plot_priority_search.py
            eval/vlm_frontend.py eval/plot_vlm_frontend.py eval/vlm_video.py eval/vlm_video_davis.py
            eval/h7_baselines.py eval/coverage_table.py eval/dynamic_ior.py eval/dynamic_ior_robustness.py
            eval/check_scanpath.py
            eval/compare_scanpath_json.py tools/compare_replication.py)
    # (eval/replication.py imports numpy: its --help runs under the eval venv, below)
        get_filename_component(script_name ${script} NAME_WE)
        add_test(NAME help_${script_name}
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/${script} --help)
        set_tests_properties(help_${script_name} PROPERTIES PASS_REGULAR_EXPRESSION "usage")
    endforeach()

    # M13 gated recognition, smoke: the hog-person processor gated by attention
    # over a short vtest prefix, scored against its own full-frame baseline. The
    # CLI runs three times (full-frame + one gated cadence); "summary:" prints
    # only after both arms scored.
    add_test(NAME gated_recognition_smoke
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/eval/gated_recognition.py
                --binary $<TARGET_FILE:attention>
                --video ${CMAKE_SOURCE_DIR}/data/samples/video/vtest.avi
                --config ${CMAKE_SOURCE_DIR}/configs/attend.yaml
                --frames 24 --cadence dwell
                --out ${CMAKE_BINARY_DIR}/gated_smoke
        WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
    set_tests_properties(gated_recognition_smoke PROPERTIES
        PASS_REGULAR_EXPRESSION "summary:")

    set(BEHAVIORAL_IMAGES input inputc)
    foreach(img IN LISTS BEHAVIORAL_IMAGES)
        add_test(NAME emit_json_${img}
            COMMAND attention ${CMAKE_SOURCE_DIR}/data/test_images/${img}.png
                    --no-display --emit-json ${CMAKE_BINARY_DIR}/behavioral/${img}.json
            WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
        set_tests_properties(emit_json_${img} PROPERTIES FIXTURES_SETUP ${img}_json)

        add_test(NAME scanpath_${img}
            COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/eval/compare_scanpaths.py
                    ${CMAKE_SOURCE_DIR}/tests/golden/${img}/result.json
                    ${CMAKE_BINARY_DIR}/behavioral/${img}.json
                    --pos-tol 20 --order-tol 1)
        set_tests_properties(scanpath_${img} PROPERTIES FIXTURES_REQUIRED ${img}_json)
    endforeach()

    # Python eval-layer unit tests + report smoke test (need the eval venv:
    # python3 -m venv eval/.venv && eval/.venv/bin/pip install -r eval/requirements.txt)
    set(EVAL_PYTHON ${CMAKE_SOURCE_DIR}/eval/.venv/bin/python)
    if(EXISTS ${EVAL_PYTHON})
        add_test(NAME eval_unit
            COMMAND ${EVAL_PYTHON} -m unittest discover -s tests
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/eval)
        # tests/test_cli_provenance.py drives the binary; without the variable it skips.
        set_tests_properties(eval_unit PROPERTIES ENVIRONMENT "ATTENTION_BINARY=$<TARGET_FILE:attention>")

        # M17 priority-map search, smoke: 1 seed through all four ablation arms
        # (scene generation needs numpy, hence the venv). "summary:" prints only
        # after every arm scored.
        add_test(NAME priority_search_smoke
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/priority_search.py
                    --binary $<TARGET_FILE:attention> --seeds 1 --frames 24
                    --out ${CMAKE_BINARY_DIR}/priority_smoke
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(priority_search_smoke PROPERTIES
            PASS_REGULAR_EXPRESSION "summary:")

        # M18 VLM front-end, smoke: the synthetic-item end-to-end check on the
        # mock backend (needs PIL, hence the venv; no dataset, no model — the
        # mock is explicit since the harness defaults to a local Ollama). The
        # attention fovea crop must deliver the small target the token-matched
        # uniform downsample loses, and the oracle / top-down arms' crops must
        # land on it (the mock grounds perfectly, so this checks the
        # relevance-map -> priority-map -> fixation plumbing) — --check exits
        # non-zero otherwise.
        add_test(NAME vlm_frontend_smoke
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/vlm_frontend.py
                    --binary $<TARGET_FILE:attention> --demo --check --backend mock
                    --oracle --top-down
                    --out ${CMAKE_BINARY_DIR}/vlm_smoke
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        # Gate on the exit code: --check prints "summary:" only after passing,
        # and sys.exit(...) on failure — do NOT set PASS_REGULAR_EXPRESSION
        # (it would make CTest ignore the exit code). FAIL_REGULAR_EXPRESSION
        # catches an unraised traceback too.
        set_tests_properties(vlm_frontend_smoke PROPERTIES
            FAIL_REGULAR_EXPRESSION "check failed;Traceback;Error")

        # M19 video front-end, smoke: one small tagged scene through both
        # stage-2 behaviors and every arm on the mock (legibility oracle).
        # --check is plumbing, not the hypothesis: the oracle crops read every
        # code and the budget-matched frames don't.
        add_test(NAME vlm_video_smoke
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/vlm_video.py
                    --binary $<TARGET_FILE:attention> --backend mock --seeds 1 --frames 16 --check
                    --out ${CMAKE_BINARY_DIR}/vlm_video_smoke
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(vlm_video_smoke PROPERTIES
            FAIL_REGULAR_EXPRESSION "check failed;Traceback;Error")
        # H7 baselines, smoke: a tiny scene per colour condition through every
        # model-free arm; plumbing only (oracle delivers all, frames none,
        # colour-keyed collapses on same-colour scenes).
        add_test(NAME h7_baselines_smoke
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/h7_baselines.py
                    --binary $<TARGET_FILE:attention> --check --out ${CMAKE_BINARY_DIR}/h7_baselines_smoke
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(h7_baselines_smoke PROPERTIES
            FAIL_REGULAR_EXPRESSION "check failed;Traceback;Error")
        # H1 study harness, smoke: one generated scene of one regime through every
        # arm (incl. the motion-compensated spatial baseline and persistent identity)
        add_test(NAME dynamic_ior_smoke
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/dynamic_ior.py
                    --binary $<TARGET_FILE:attention> --regime standard --seeds 1
                    --out ${CMAKE_BINARY_DIR}/dynamic_ior_smoke
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(dynamic_ior_smoke PROPERTIES
            PASS_REGULAR_EXPRESSION "summary:" FAIL_REGULAR_EXPRESSION "Traceback")
        # Recognition-scheduler pilot, smoke: one short synthetic scene through the real
        # tracker, replayed under a few policies (docs/RECOGNITION_SCHEDULER_PILOT.md)
        # The ledger of scene seeds: the tool answers --help, and the shipped
        # ledger loads (an overlap or a claim without its design is an error).
        add_test(NAME help_seed_registry
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/seed_registry.py --help)
        set_tests_properties(help_seed_registry PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        add_test(NAME seed_registry_loads
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/seed_registry.py list)
        set_tests_properties(seed_registry_loads PROPERTIES PASS_REGULAR_EXPRESSION "development")
        add_test(NAME help_make_dynamic_scene
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/tools/make_dynamic_scene.py --help)
        set_tests_properties(help_make_dynamic_scene PROPERTIES PASS_REGULAR_EXPRESSION "usage")

        add_test(NAME help_recognition_scheduler
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/recognition_scheduler.py --help)
        set_tests_properties(help_recognition_scheduler PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        add_test(NAME recognition_scheduler_smoke
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/recognition_scheduler.py
                    --binary $<TARGET_FILE:attention> --check
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(recognition_scheduler_smoke PROPERTIES
            PASS_REGULAR_EXPRESSION "check passed" FAIL_REGULAR_EXPRESSION "Traceback")
        # M11 scanpaths vs human: --help (imports numpy, hence the venv) + the
        # synthetic stack check (ceiling and map-driven readout clear the
        # floors; MultiMatch/ScanMatch/readout/ceiling exercised end to end,
        # no dataset/scipy/binary). Gated on the exit code like vlm above.
        add_test(NAME help_plot_h1_robustness
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/plot_h1_robustness.py --help)
        set_tests_properties(help_plot_h1_robustness PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        add_test(NAME help_scanpath_vs_human
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/scanpath_vs_human.py --help)
        set_tests_properties(help_scanpath_vs_human PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        add_test(NAME scanpath_vs_human_smoke
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/scanpath_vs_human.py --demo --check
                    --out ${CMAKE_BINARY_DIR}/scanpath_smoke
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(scanpath_vs_human_smoke PROPERTIES
            FAIL_REGULAR_EXPRESSION "check failed;Traceback;Error")
        # Replication dossier (M10), smoke: three experiments end to end through
        # --emit-features (absolute feature maps; also in --stereo mode); the values themselves are
        # asserted by tests/test_thesis_features.cpp.
        # H4 follow-up: does the model look at faces where humans do? Imports
        # numpy/PIL, hence the venv; the run itself needs MIT1003.
        add_test(NAME help_face_coverage
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/face_coverage.py --help)
        set_tests_properties(help_face_coverage PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        # M20 learned top-down weights: --help imports coco_search (PIL), hence
        # the venv. The rule itself is tested in C++ (test_top_down_weights.cpp);
        # a smoke run would need COCO-Search18, which is not in the repo.
        add_test(NAME help_top_down_weights
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/top_down_weights.py --help)
        set_tests_properties(help_top_down_weights PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        # The demo compositor (docs/DEMO_STEREO_SCENE.md): --help needs numpy and
        # PIL, hence the venv. There is no smoke run — composing needs a trace
        # and the rendered scene, which is a Blender dependency and 175 MB.
        add_test(NAME help_visualize_demo
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/visualize_demo.py --help)
        set_tests_properties(help_visualize_demo PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        # The check scripts of the December 2026 review
        # (docs/review-2026-12/appendix): --help imports numpy and PIL, hence
        # the venv. No smoke run: three of them need MIT1003, and all four
        # only reproduce figures that the review's documents quote.
        foreach(script check_first_fixation core1_noise_frames h4_centre_controlled h4_drop_first)
            add_test(NAME help_${script}
                COMMAND ${EVAL_PYTHON}
                        ${CMAKE_SOURCE_DIR}/docs/review-2026-12/appendix/scripts/${script}.py --help)
            set_tests_properties(help_${script} PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        endforeach()
        # The H9 oracle harness (docs/H9_ORACLE.md): --help only; a run needs DAVIS.
        add_test(NAME help_h9_oracle
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/h9_oracle.py --help)
        set_tests_properties(help_h9_oracle PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        # The exploratory scripts behind docs/FIXED_SCALE_FUSION.md: --help only.
        # They import numpy, PIL, scipy or matplotlib and one of them finds the
        # eval package relative to the repository root, hence the venv and the
        # working directory. The runs need the built binary and, for four of
        # them, data that is not in the repository.
        foreach(script fixed_scale_mit1003 fixed_scale_noise_table fixed_scale_quiet_periods
                quiet_real_prepare quiet_real_run quiet_real_report)
            add_test(NAME help_${script}
                COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/exploratory/${script}.py --help
                WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
            set_tests_properties(help_${script} PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        endforeach()
        add_test(NAME help_replication
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/replication.py --help)
        set_tests_properties(help_replication PROPERTIES PASS_REGULAR_EXPRESSION "usage")
        add_test(NAME replication_smoke
            COMMAND ${EVAL_PYTHON} ${CMAKE_SOURCE_DIR}/eval/replication.py
                    --binary $<TARGET_FILE:attention> --only shapes,exclusivity,stereo-rds --no-plots
                    --out ${CMAKE_BINARY_DIR}/replication_smoke
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR})
        set_tests_properties(replication_smoke PROPERTIES
            PASS_REGULAR_EXPRESSION "results:" FAIL_REGULAR_EXPRESSION "Traceback")
        add_test(NAME eval_report_smoke
            COMMAND ${EVAL_PYTHON} -m attention_eval.report
                    ${CMAKE_SOURCE_DIR}/tests/golden/inputc/result.json
                    ${CMAKE_SOURCE_DIR}/tests/golden/thesis_inputc/result.json
                    --names modern-default thesis-profile
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/eval)

        # Modern-track benchmark (M7): the C++ thesis model vs the Python modern
        # models, cross-model, over two thesis images. Exercises the full path
        # (model runners → interchange → aggregate report).
        add_test(NAME eval_benchmark_smoke
            COMMAND ${EVAL_PYTHON} -m attention_eval.benchmark
                    --images ${CMAKE_SOURCE_DIR}/data/test_images/input.png
                             ${CMAKE_SOURCE_DIR}/data/test_images/inputc.png
                    --out ${CMAKE_BINARY_DIR}/benchmark_smoke
                    --model cpp:$<TARGET_FILE:attention>:${CMAKE_SOURCE_DIR}/configs/thesis/thesis.yaml=thesis
                    --model spectral-residual --model center-bias --reference thesis
                    --report ${CMAKE_BINARY_DIR}/benchmark_smoke/report.md
            WORKING_DIRECTORY ${CMAKE_SOURCE_DIR}/eval)
    else()
        message(STATUS "eval/.venv not found - Python eval tests disabled")
    endif()

    # Stereo profile (disparity feature + 3D neural-field selection) behavioral
    # golden, on the deterministic synthetic stereo pair (M5).
    add_test(NAME emit_json_stereo
        COMMAND attention --stereo
                ${CMAKE_SOURCE_DIR}/data/test_images/stereo/left.png
                ${CMAKE_SOURCE_DIR}/data/test_images/stereo/right.png
                --config ${CMAKE_SOURCE_DIR}/configs/thesis/stereo.yaml
                --emit-json ${CMAKE_BINARY_DIR}/behavioral/stereo.json
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(emit_json_stereo PROPERTIES FIXTURES_SETUP stereo_json)

    add_test(NAME scanpath_stereo
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/eval/compare_scanpaths.py
                ${CMAKE_SOURCE_DIR}/tests/golden/stereo/result.json
                ${CMAKE_BINARY_DIR}/behavioral/stereo.json
                --pos-tol 20 --order-tol 1)
    set_tests_properties(scanpath_stereo PROPERTIES FIXTURES_REQUIRED stereo_json)

    # A stereo stream through --attend (--right) with a per-frame trace: the
    # depth feature needs a right image on every frame, and the trace is what
    # the visualization reads (docs/DEMO_STEREO_SCENE.md).
    add_test(NAME attend_stereo_trace
        COMMAND attention --attend ${CMAKE_SOURCE_DIR}/data/test_images/stereo_seq/left
                --right ${CMAKE_SOURCE_DIR}/data/test_images/stereo_seq/right
                --config ${CMAKE_SOURCE_DIR}/configs/demo_stereo.yaml
                --no-save-frames
                --output ${CMAKE_BINARY_DIR}/attend_stereo
                --emit-trace ${CMAKE_BINARY_DIR}/attend_stereo/trace
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(attend_stereo_trace PROPERTIES PASS_REGULAR_EXPRESSION "Saved trace")

    # A right image without a stereo feature in the config would be read and
    # discarded; both entry points refuse instead of running monocular.
    add_test(NAME stereo_needs_stereo_feature
        COMMAND attention --stereo ${CMAKE_SOURCE_DIR}/data/test_images/stereo/left.png
                ${CMAKE_SOURCE_DIR}/data/test_images/stereo/right.png
                --config ${CMAKE_SOURCE_DIR}/configs/modern.yaml --no-display
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(stereo_needs_stereo_feature PROPERTIES
        PASS_REGULAR_EXPRESSION "no stereo feature is enabled" FAIL_REGULAR_EXPRESSION "Peaks detected")
    add_test(NAME attend_right_needs_stereo_feature
        COMMAND attention --attend ${CMAKE_SOURCE_DIR}/data/test_images/stereo_seq/left
                --right ${CMAKE_SOURCE_DIR}/data/test_images/stereo_seq/right
                --config ${CMAKE_SOURCE_DIR}/configs/attend.yaml --no-save-frames
                --output ${CMAKE_BINARY_DIR}/attend_right_refused
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(attend_right_needs_stereo_feature PROPERTIES
        PASS_REGULAR_EXPRESSION "no stereo feature is enabled" FAIL_REGULAR_EXPRESSION "Attend complete")

    # AttentionSystem (M6): second stage + Exploration behavior over the
    # synthetic motion sequence, under the compiled-in default profile. Checked
    # by behaviour, not against a golden: frame 0 is pure noise, the first focus
    # falls on whichever noise fragment rounding favours (macOS and the Linux CI
    # disagree), and the dwell carries that choice through all three frames. What
    # the sequence determines: a focus on every frame, and the moving patch
    # (at 150,100 in the last frame) has become an object file.
    add_test(NAME emit_scanpath_attend
        COMMAND attention --attend ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq
                --output ${CMAKE_BINARY_DIR}/attend
                --emit-scanpath ${CMAKE_BINARY_DIR}/attend/scanpath.json
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(emit_scanpath_attend PROPERTIES FIXTURES_SETUP attend_scanpath)

    add_test(NAME scanpath_attend
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/eval/check_scanpath.py
                ${CMAKE_BINARY_DIR}/attend/scanpath.json
                --frames 3 --object-near 150,100 --tol 25)
    set_tests_properties(scanpath_attend PROPERTIES FIXTURES_REQUIRED attend_scanpath)

    # The same over the thesis-track second-stage profile (the one H1 runs on:
    # colour contrast in MTM, exclusivity — docs/adr/0005)
    add_test(NAME emit_scanpath_thesis_attend
        COMMAND attention --attend ${CMAKE_SOURCE_DIR}/data/test_images/motion_seq
                --config ${CMAKE_SOURCE_DIR}/configs/thesis/attend.yaml
                --output ${CMAKE_BINARY_DIR}/thesis_attend
                --emit-scanpath ${CMAKE_BINARY_DIR}/thesis_attend/scanpath.json
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(emit_scanpath_thesis_attend PROPERTIES FIXTURES_SETUP thesis_attend_scanpath)

    add_test(NAME scanpath_thesis_attend
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/eval/compare_scanpath_json.py
                ${CMAKE_SOURCE_DIR}/tests/golden/thesis_attend/scanpath.json
                ${CMAKE_BINARY_DIR}/thesis_attend/scanpath.json
                --pos-tol 20)
    set_tests_properties(scanpath_thesis_attend PROPERTIES FIXTURES_REQUIRED thesis_attend_scanpath)

    # Thesis profile (neural-field selection) behavioral golden
    add_test(NAME emit_json_thesis_inputc
        COMMAND attention --config ${CMAKE_SOURCE_DIR}/configs/thesis/thesis.yaml
                ${CMAKE_SOURCE_DIR}/data/test_images/inputc.png
                --no-display --emit-json ${CMAKE_BINARY_DIR}/behavioral/thesis_inputc.json
        WORKING_DIRECTORY ${CMAKE_BINARY_DIR})
    set_tests_properties(emit_json_thesis_inputc PROPERTIES FIXTURES_SETUP thesis_inputc_json)

    add_test(NAME scanpath_thesis_inputc
        COMMAND ${Python3_EXECUTABLE} ${CMAKE_SOURCE_DIR}/eval/compare_scanpaths.py
                ${CMAKE_SOURCE_DIR}/tests/golden/thesis_inputc/result.json
                ${CMAKE_BINARY_DIR}/behavioral/thesis_inputc.json
                --pos-tol 20 --order-tol 1)
    set_tests_properties(scanpath_thesis_inputc PROPERTIES FIXTURES_REQUIRED thesis_inputc_json)
else()
    message(WARNING "Python3 not found - behavioral scanpath tests disabled")
endif()
