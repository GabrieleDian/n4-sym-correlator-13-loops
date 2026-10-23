"""Most tests read the published data in data/f_graphs (`bash scripts/fetch_published.sh`, README "Data"), directly or
through the files built from it under data/ (docs/REPRODUCE.md, step 0.2). The fast tests below need it: without
data/f_graphs they are skipped, with this reason, and every other test runs and may fail. The list is the set of fast
tests that failed in a fresh clone without data, each on a missing file under data/, and only those. A new test that
needs the data belongs here, or has its own skip condition."""
from pathlib import Path

import pytest

DATA = Path(__file__).resolve().parents[1] / "data"
REASON = "needs the published data in data/f_graphs: bash scripts/fetch_published.sh"

NEEDS_DATA = {
    "test_cascade_solver.py": {
        "test_anchored_and_joint_rederive_6_5",
    },
    "test_checkpoint_integrity.py": {
        "test_a_resume_does_not_open_the_root_before_its_checkpoint_is_accepted",
        "test_the_root_is_never_created_by_anything_but_a_fresh_stream_run",
    },
    "test_closure_recheck.py": {
        "test_load_recheck_accepts_this_runs_stopped_closure",
        "test_load_recheck_refuses",
        "test_load_recheck_refuses_what_the_run_does_not_carry",
    },
    "test_cusp_rule.py": {
        "test_2_to_1_k5_image_matches",
        "test_3_to_2_single_equation",
        "test_all_coefficients_are_fractions",
        "test_equation_order_deterministic",
        "test_equation_roundtrip",
        "test_substitution_small_loops",
    },
    "test_embedding_cusp.py": {
        "test_covers_matches_components",
        "test_embedding_candidates_are_planar_and_connected",
        "test_embedding_equation_keys_are_dataset_indices",
        "test_embedding_matches_push_fast",
        "test_faces_cache_matches_uncached",
        "test_pinch_back_guard_never_fires",
        "test_preimage_cert_equals_graph_key",
    },
    "test_graph_and_canonical.py": {
        "test_aut_anchors",
        "test_canonical_relabeling_invariance",
        "test_canonical_round_trip",
        "test_certs_distinct_loop7",
        "test_loop2_is_k6_minus_perfect_matching",
        "test_weights_validated_loops_1_to_7",
    },
    "test_highlights_and_pinch.py": {
        "test_n6_cusp_orbits",
        "test_n6_double_triangle_orbit",
        "test_no_double_pole_images_below_loop8",
        "test_pinch_6_to_5_gives_k5",
        "test_pinch_761_762",
    },
    "test_outofcore.py": {
        "test_outofcore_matches_inram",
        "test_outofcore_nauty_engine_matches",
    },
    "test_planarity_backend.py": {
        "test_backend_agreement_on_pinch_images_7_6",
    },
    "test_r2_fixes.py": {
        "test_the_cli_refuses_an_oversubscribed_srun_layout",
    },
    "test_sharded.py": {
        "test_packed_index_is_the_dict_it_replaces_and_refuses_a_foreign_sidecar",
        "test_packed_loop_validates_its_offset_arrays_at_open",
        "test_producer_startup_binds_the_state_manifest_and_every_file_behind_it",
    },
    "test_sideways_embed.py": {
        "test_chord_guard_is_p1",
        "test_embed_matches_class_walk_loop6",
        "test_fc_embed_fallback_none_on_kappa2_h0",
        "test_fc_embed_matches_class_walk_loop6",
        "test_fc_embed_rejects_chordless_cusp",
        "test_planar_image_rejected",
    },
    "test_sideways_gen.py": {
        "test_class_walk_matches_full_lattice",
        "test_classes_mode_matches_auto",
        "test_dataset_subset_exact",
        "test_dataset_system_guards_and_k5",
        "test_dataset_system_matches_push",
        "test_full_lattice_mode_agrees",
        "test_seed_cert_reuse",
        "test_sideways_gen_matches_unpinch",
        "test_sideways_system_matches_push",
        "test_subset_mode",
    },
    "test_solver_and_rederivation.py": {
        "test_rederive_anchored_small",
        "test_rederive_joint_small",
    },
    "test_square_rule.py": {
        "test_cross_check_face_level",
        "test_direct_squares_subset_of_cusp_equalities",
        "test_loop2_square_gives_k5_equality",
        "test_square_faces_structure",
        "test_square_substitution",
    },
    "test_triangle_closure.py": {
        "test_an_image_with_a_v_free_double_triangle_has_no_dtless_preimage",
        "test_the_dtless_subfibre_is_the_dtless_part_of_the_full_fibre",
    },
    "test_triangle_rule.py": {
        "test_all_triangle_coefficients_are_fractions",
        "test_shrink_images_have_weight6_vertex",
        "test_triangle_equation_roundtrip",
        "test_triangle_substitution",
    },
    "test_unpinch.py": {
        "test_unpinch_matches_push",
    },
    "test_unshrink.py": {
        "test_forward_shrink_recovers_the_image",
        "test_gate_switches_do_not_change_the_answer",
        "test_pull_reproduces_push_on_every_image",
        "test_pull_would_fail_if_a_term_were_dropped",
        "test_uncollapse_edge_recovers_the_image",
    },
    "test_wsa_highlight_certs.py": {
        "test_aut_group_witness",
        "test_highlighted_certs_relabeling_invariant",
        "test_symmetry_factors_match_direct_tagged_ir",
    },
}


def pytest_collection_modifyitems(config, items):
    if (DATA / "f_graphs").is_dir():
        return
    skip = pytest.mark.skip(reason=REASON)
    for item in items:
        if item.originalname in NEEDS_DATA.get(item.path.name, ()):
            item.add_marker(skip)
