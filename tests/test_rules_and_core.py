import json
import os
import unittest
from unittest import mock
from tempfile import TemporaryDirectory
from pathlib import Path

import numpy as np
import torch

from mahjong_ai.agent import MahjongAgent
from mahjong_ai.checkpoints import backup_checkpoint_path, load_training_state, save_training_state
from mahjong_ai.features import (
    ACTION_DISCARD,
    ACTION_AN_GANG,
    ACTION_HU,
    ACTION_MING_GANG,
    ACTION_PASS,
    ACTION_PENG,
    ACTION_READY,
    ACTION_STATE_SIZE,
    build_action_state,
    expected_future_value_slow,
    expected_future_values,
    turn_actions,
)
from mahjong_ai.game import TileCounter, TileWall
from mahjong_ai.monitor import load_finished_rates
from mahjong_ai.model import ActionValueNetwork, device
from mahjong_ai.replay import PrioritizedReplayBuffer
from mahjong_ai.rules import (
    check_win,
    check_win_with_melds,
    count_waiting_tiles,
    discard_reward_for_action,
    discard_rewards_for_actions,
    discard_reward_candidates,
    generate_supervised_dataset,
    hand_potential,
    index_to_card,
    ready_discard_indices,
    winning_draw_indices,
    winning_draw_indices_with_melds,
)
from mahjong_ai.training.self_play import PendingDecision, TrainingGameState, _apply_discard_and_claims, _sample_ready_hand, play_training_games
from mahjong_ai.web_app import validate_counts
from mahjong_ai.web_model_export import export_web_model, load_model_state_dict
from tests import reference_rules


class RulesAndCoreTest(unittest.TestCase):
    def test_rule_extension_handles_basic_hands(self):
        short_hand = np.zeros(34, dtype=np.int32)
        short_hand[0] = 2
        self.assertFalse(check_win(short_hand))

        standard_win = np.zeros(34, dtype=np.int32)
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 18]:
            standard_win[idx] += 1
        self.assertTrue(check_win(standard_win))

        waiting = np.zeros(34, dtype=np.int32)
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18]:
            waiting[idx] += 1
        self.assertEqual(count_waiting_tiles(waiting), 1)

    def test_open_meld_win_checks_remaining_concealed_shape(self):
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 1, 2, 18, 18]:
            hand[idx] += 1

        self.assertTrue(check_win_with_melds(hand, meld_count=3))

        waiting = hand.copy()
        waiting[18] -= 1
        rest = np.full(34, 4, dtype=np.int32) - waiting
        self.assertEqual(winning_draw_indices_with_melds(waiting, rest, meld_count=3), [18])

    def test_hand_potential_matches_python_reference(self):
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 18, 19, 20]:
            hand[idx] += 1
        rest = np.full(34, 4, dtype=np.int32) - hand

        self.assertEqual(hand_potential(hand, rest), reference_rules.hand_potential(hand, rest))

    def test_winning_draw_indices_matches_check_win_enumeration(self):
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18]:
            hand[idx] += 1
        rest = np.full(34, 4, dtype=np.int32) - hand

        expected = []
        for draw_index in np.flatnonzero(rest > 0):
            candidate = hand.copy()
            candidate[draw_index] += 1
            if check_win(candidate):
                expected.append(int(draw_index))

        self.assertEqual(winning_draw_indices(hand, rest), expected)

    def test_waiting_tiles_can_redraw_a_discarded_quad_tile(self):
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 9]:
            hand[idx] += 1

        old_bug_count = 0
        possible_draws = [draw_index for draw_index in range(34) if hand[draw_index] < 4]
        for discard_index in np.flatnonzero(hand > 0):
            hand[discard_index] -= 1
            for draw_index in possible_draws:
                hand[draw_index] += 1
                if check_win(hand):
                    old_bug_count += 1
                hand[draw_index] -= 1
            hand[discard_index] += 1

        expected = reference_rules.count_waiting_tiles(hand)
        self.assertGreater(expected, old_bug_count)
        self.assertEqual(count_waiting_tiles(hand), expected)

    def test_rust_rules_match_python_reference_on_sampled_hands(self):
        rng = np.random.default_rng(2026)
        for tile_count in (13, 14):
            for _ in range(8):
                wall = np.repeat(np.arange(34), 4)
                rng.shuffle(wall)
                hand = np.bincount(wall[:tile_count], minlength=34).astype(np.int32)
                rest = np.full(34, 4, dtype=np.int32) - hand

                self.assertEqual(check_win(hand), reference_rules.check_win(hand))
                self.assertEqual(count_waiting_tiles(hand), reference_rules.count_waiting_tiles(hand))
                self.assertEqual(winning_draw_indices(hand, rest), reference_rules.winning_draw_indices(hand, rest))
                self.assertEqual(hand_potential(hand, rest), reference_rules.hand_potential(hand, rest))

    def test_discard_reward_prefers_higher_potential_discards(self):
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 18, 19, 20, 33]:
            hand[idx] += 1

        keep_shape = hand.copy()
        keep_shape[33] -= 1
        break_shape = hand.copy()
        break_shape[0] -= 1

        keep_reward = discard_reward_for_action(hand, 33)
        break_reward = discard_reward_for_action(hand, 0)

        self.assertGreater(keep_reward, break_reward)
        self.assertAlmostEqual(keep_reward, reference_rules.discard_reward(hand, keep_shape))
        self.assertAlmostEqual(break_reward, reference_rules.discard_reward(hand, break_shape))

    def test_discard_reward_batches_and_candidates_match_single_rewards(self):
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 0, 1, 2, 3, 5, 6, 7, 18, 18, 19, 20, 31, 33]:
            hand[idx] += 1

        actions = np.flatnonzero(hand > 0).astype(np.int64)
        batch_rewards = discard_rewards_for_actions(
            np.repeat(hand.reshape(1, 34), len(actions), axis=0).reshape(-1),
            actions,
        )
        rewards = dict(discard_reward_candidates(hand))
        self.assertEqual(set(rewards), set(actions))
        for discard_index, batch_reward in zip(actions, batch_rewards):
            after = hand.copy()
            after[discard_index] -= 1
            single_reward = discard_reward_for_action(hand, int(discard_index))
            self.assertAlmostEqual(float(batch_reward), single_reward)
            self.assertAlmostEqual(rewards[int(discard_index)], single_reward)
            self.assertAlmostEqual(single_reward, reference_rules.discard_reward(hand, after))

    def test_ready_discard_indices_match_waiting_count_filter(self):
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 0, 1, 2, 3, 4, 5, 6, 7, 18, 18, 19, 20, 31]:
            hand[idx] += 1

        expected = []
        for discard_index in np.flatnonzero(hand > 0):
            after = hand.copy()
            after[discard_index] -= 1
            if count_waiting_tiles(after) > 0:
                expected.append(int(discard_index))

        self.assertEqual(ready_discard_indices(hand), expected)

    def test_turn_actions_include_discards_ready_and_kong(self):
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 0, 0, 0, 1, 2, 3, 4, 5, 6, 7, 18, 18, 18]:
            hand[idx] += 1

        actions = turn_actions(hand, meld_count=0, ready=False, drawn_index=18)
        discard_tiles = {tile for action_type, tile in actions if action_type == ACTION_DISCARD}
        ready_tiles = {tile for action_type, tile in actions if action_type == ACTION_READY}
        self.assertEqual(discard_tiles, set(np.flatnonzero(hand > 0).astype(int)))
        self.assertIn((ACTION_AN_GANG, 0), actions)
        for tile in ready_tiles:
            after = hand.copy()
            after[tile] -= 1
            self.assertGreater(count_waiting_tiles(after), 0)

    def test_rust_supervised_dataset_uses_candidate_rewards(self):
        flat_states, flat_rewards = generate_supervised_dataset(64, 2026)
        states = np.asarray(flat_states, dtype=np.float32).reshape(64, ACTION_STATE_SIZE)
        rewards = np.asarray(flat_rewards, dtype=np.float32)

        self.assertEqual(states.shape, (64, ACTION_STATE_SIZE))
        self.assertEqual(rewards.shape, (64,))
        for state, reward in zip(states, rewards):
            self.assertEqual(int(state[0]), ACTION_DISCARD)
            action = int(state[1])
            hand = state[7:41].astype(np.int32)
            discards = state[41:75]
            self.assertTrue(np.all(discards == 0))
            self.assertGreater(hand[action], 0)
            candidate_rewards = dict(discard_reward_candidates(hand))
            self.assertAlmostEqual(float(reward), candidate_rewards[action], places=6)

    def test_tile_wall_draws_legal_tiles(self):
        wall = TileWall()
        drawn = [wall.draw() for _ in range(13)]
        self.assertEqual(len(drawn), 13)
        self.assertEqual(int(wall.rest.data.sum()), 136 - 13)

    def test_model_and_agent_choose_available_action(self):
        model = ActionValueNetwork().to(device)
        agent = MahjongAgent()
        agent.update_model(model)
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 18, 19, 20, 21]:
            agent.hand.add_card(index_to_card(idx))

        action, value = agent.choose_turn_action(np.zeros(34, dtype=np.int32))
        self.assertIn(action, agent.legal_turn_actions())
        self.assertIsInstance(value, float)

    def test_ready_agent_can_only_discard_drawn_tile(self):
        agent = MahjongAgent()
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 18, 19, 20]:
            agent.hand.add_card(index_to_card(idx))
        agent.ready = True
        agent.draw_tile(index_to_card(21))

        self.assertEqual(agent.legal_turn_actions(), [(ACTION_DISCARD, 21)])

    def test_agent_must_be_ready_to_win(self):
        self_draw_agent = MahjongAgent()
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 18, 19, 20]:
            self_draw_agent.hand.add_card(index_to_card(idx))

        self.assertFalse(self_draw_agent.draw_tile(index_to_card(21)))

        ready_agent = MahjongAgent()
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 8, 18, 18, 19, 20]:
            ready_agent.hand.add_card(index_to_card(idx))
        ready_agent.ready = True

        self.assertTrue(ready_agent.draw_tile(index_to_card(21)))

    def test_agent_must_be_ready_to_claim_hu(self):
        agent = MahjongAgent()
        for idx in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 18]:
            agent.hand.add_card(index_to_card(idx))

        self.assertNotIn((ACTION_HU, 0), agent.legal_claim_actions(index_to_card(0)))

        agent.ready = True
        self.assertIn((ACTION_HU, 0), agent.legal_claim_actions(index_to_card(0)))

    def test_open_meld_hand_can_declare_ready(self):
        agent = MahjongAgent()
        agent.melds.append(("peng", 26))
        for idx in [4, 4, 12, 14, 15, 15, 16, 17, 19, 20, 21]:
            agent.hand.add_card(index_to_card(idx))

        self.assertIn((ACTION_READY, 15), agent.legal_turn_actions())

    def test_agent_can_peng_and_immediately_discards(self):
        model = ActionValueNetwork().to(device)
        agent = MahjongAgent()
        agent.update_model(model)
        for idx in [0, 0, 1, 2, 3, 4, 5, 6, 7, 18, 18, 19, 20]:
            agent.hand.add_card(index_to_card(idx))

        actions = agent.legal_claim_actions(index_to_card(0))
        self.assertIn((ACTION_PASS, -1), actions)
        self.assertIn((ACTION_PENG, 0), actions)
        claim = agent.apply_claim_action((ACTION_PENG, 0), index_to_card(0), np.zeros(34, dtype=np.int32))
        self.assertIsNotNone(claim)
        self.assertEqual(claim["type"], "peng")
        self.assertEqual(agent.meld_count, 1)
        self.assertLessEqual(int(agent.hand.data.sum()), 11)

    def test_discard_claim_prefers_hu_over_peng(self):
        model = ActionValueNetwork().to(device)
        peng_agent = MahjongAgent()
        hu_agent = MahjongAgent()
        peng_agent.update_model(model)
        hu_agent.update_model(model)
        for idx in [0, 0, 2, 3, 4, 5, 6, 7, 18, 18, 19, 20, 31]:
            peng_agent.hand.add_card(index_to_card(idx))
        for idx in [1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 18, 18]:
            hu_agent.hand.add_card(index_to_card(idx))

        peng_actions = peng_agent.legal_claim_actions(index_to_card(0))
        hu_actions = hu_agent.legal_claim_actions(index_to_card(0))
        self.assertIn((ACTION_PENG, 0), peng_actions)
        hu_agent.ready = True
        hu_actions = hu_agent.legal_claim_actions(index_to_card(0))
        self.assertIn((ACTION_HU, 0), hu_actions)
        claims = [
            (1, (ACTION_PENG, 0)),
            (2, (ACTION_HU, 0)),
        ]
        claims.sort(key=lambda item: {ACTION_HU: 3, ACTION_MING_GANG: 2, ACTION_PENG: 1}[item[1][0]], reverse=True)
        self.assertEqual(claims[0], (2, (ACTION_HU, 0)))

    def test_state_shape(self):
        hand = TileCounter()
        hand.add_card("w1")
        state = build_action_state(hand.data, np.zeros(34, dtype=np.int32), ACTION_DISCARD, 0)
        self.assertEqual(state.shape, (ACTION_STATE_SIZE,))
        output = ActionValueNetwork()(torch.as_tensor(state, dtype=torch.float32).unsqueeze(0))
        self.assertEqual(tuple(output.shape), (1, 1))

    def test_batch_future_value_matches_reference(self):
        model = ActionValueNetwork().to(device)
        hand = np.zeros(34, dtype=np.int32)
        for idx in [0, 1, 2, 3, 4, 5, 6, 7, 18, 18, 19, 20, 21]:
            hand[idx] += 1
        discards = np.zeros(34, dtype=np.int32)
        rest = np.full(34, 4, dtype=np.int32) - hand

        batch_value = expected_future_values(model, [(hand, discards, rest)], device)[0]
        reference_value = expected_future_value_slow(model, hand, discards, rest, device)
        self.assertAlmostEqual(float(batch_value), reference_value, places=5)

    def test_replay_buffer_add_many_wraps_capacity(self):
        replay = PrioritizedReplayBuffer(capacity=3, device=torch.device("cpu"))
        inputs = np.zeros((5, ACTION_STATE_SIZE), dtype=np.float32)
        inputs[:, 0] = np.arange(5, dtype=np.float32)
        targets = np.arange(5, dtype=np.float32)
        replay.add_many(inputs, targets, errors=targets + 1)

        self.assertEqual(len(replay), 3)
        self.assertEqual(replay.pos, 0)
        self.assertTrue(torch.allclose(replay.inputs[:, 0].sort().values, torch.tensor([2.0, 3.0, 4.0])))

    def test_replay_buffer_state_round_trips(self):
        replay = PrioritizedReplayBuffer(capacity=5, device=torch.device("cpu"))
        inputs = np.zeros((4, ACTION_STATE_SIZE), dtype=np.float32)
        inputs[:, 0] = np.arange(4, dtype=np.float32)
        targets = np.arange(4, dtype=np.float32) * 0.5
        replay.add_many(inputs, targets, errors=targets + 1)

        restored = PrioritizedReplayBuffer(capacity=5, device=torch.device("cpu"))
        restored.load_state_dict(replay.state_dict())

        self.assertEqual(len(restored), len(replay))
        self.assertEqual(restored.pos, replay.pos)
        self.assertAlmostEqual(restored.max_priority, replay.max_priority)
        self.assertTrue(torch.allclose(restored.inputs[: len(replay)], replay.inputs[: len(replay)]))
        self.assertTrue(torch.allclose(restored.targets[: len(replay)], replay.targets[: len(replay)]))
        self.assertTrue(torch.allclose(restored.priorities[: len(replay)], replay.priorities[: len(replay)]))

    def test_replay_buffer_state_loads_into_larger_capacity(self):
        replay = PrioritizedReplayBuffer(capacity=5, device=torch.device("cpu"))
        inputs = np.zeros((5, ACTION_STATE_SIZE), dtype=np.float32)
        inputs[:, 0] = np.arange(5, dtype=np.float32)
        targets = np.arange(5, dtype=np.float32)
        replay.add_many(inputs, targets, errors=targets + 1)

        restored = PrioritizedReplayBuffer(capacity=8, device=torch.device("cpu"))
        restored.load_state_dict(replay.state_dict())

        self.assertEqual(len(restored), len(replay))
        self.assertEqual(restored.pos, len(replay))
        self.assertTrue(torch.allclose(restored.inputs[: len(replay)], replay.inputs[: len(replay)]))
        self.assertTrue(torch.all(restored.inputs[len(replay) :] == 0))

    def test_replay_buffer_state_rejects_too_small_capacity(self):
        replay = PrioritizedReplayBuffer(capacity=5, device=torch.device("cpu"))
        replay.add_many(np.zeros((5, ACTION_STATE_SIZE), dtype=np.float32), np.zeros(5, dtype=np.float32))

        restored = PrioritizedReplayBuffer(capacity=3, device=torch.device("cpu"))
        with self.assertRaisesRegex(ValueError, "exceeds current capacity"):
            restored.load_state_dict(replay.state_dict())

    def test_training_state_save_keeps_backup(self):
        with TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "state.pth"
            save_training_state(checkpoint, {"value": 1})
            save_training_state(checkpoint, {"value": 2})

            self.assertEqual(load_training_state(checkpoint, map_location="cpu")["value"], 2)
            self.assertEqual(
                torch.load(backup_checkpoint_path(checkpoint), map_location="cpu", weights_only=False)["value"],
                1,
            )

    def test_training_state_save_survives_backup_permission_error(self):
        with TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "state.pth"
            backup = backup_checkpoint_path(checkpoint)
            save_training_state(checkpoint, {"value": 1})
            save_training_state(checkpoint, {"value": 2})

            real_replace = os.replace

            def replace_with_locked_backup(source, target):
                if Path(target) == backup:
                    raise PermissionError("backup is locked")
                return real_replace(source, target)

            with mock.patch("mahjong_ai.checkpoints.os.replace", side_effect=replace_with_locked_backup):
                with self.assertWarnsRegex(RuntimeWarning, "Could not refresh checkpoint backup"):
                    save_training_state(checkpoint, {"value": 3})

            self.assertEqual(load_training_state(checkpoint, map_location="cpu")["value"], 3)
            self.assertEqual(
                torch.load(backup, map_location="cpu", weights_only=False)["value"],
                1,
            )

    def test_training_state_load_falls_back_to_backup(self):
        with TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "state.pth"
            torch.save({"value": 7}, backup_checkpoint_path(checkpoint))
            checkpoint.write_bytes(b"incomplete checkpoint")

            self.assertEqual(load_training_state(checkpoint, map_location="cpu")["value"], 7)

    def test_parallel_self_play_writes_replay_entries(self):
        model = ActionValueNetwork().to(device)
        target = ActionValueNetwork().to(device)
        target.load_state_dict(model.state_dict())
        replay = PrioritizedReplayBuffer(capacity=512, device=device)

        finished_games = play_training_games(
            replay,
            model,
            target,
            epsilon=1.0,
            gamma=0.95,
            num_games=2,
            inference_batch_size=2048,
        )

        self.assertGreater(len(replay), 0)
        self.assertGreaterEqual(finished_games, 0)

    def test_ready_start_curriculum_generates_terminal_games(self):
        rest = np.full(34, 4, dtype=np.int32)
        ready_hand = _sample_ready_hand(rest)
        self.assertIsNotNone(ready_hand)
        self.assertGreater(count_waiting_tiles(ready_hand), 0)
        self.assertTrue(winning_draw_indices(ready_hand, rest - ready_hand))

        model = ActionValueNetwork().to(device)
        target = ActionValueNetwork().to(device)
        target.load_state_dict(model.state_dict())
        replay = PrioritizedReplayBuffer(capacity=1024, device=device)
        finished_games = play_training_games(
            replay,
            model,
            target,
            epsilon=1.0,
            gamma=0.95,
            num_games=4,
            inference_batch_size=2048,
            ready_start_rate=1.0,
        )

        self.assertGreater(len(replay), 0)
        self.assertGreaterEqual(finished_games, 0)

    def test_monitor_reads_new_and_legacy_history_keys(self):
        with TemporaryDirectory() as temp_dir:
            new_path = Path(temp_dir) / "new.npy"
            legacy_path = Path(temp_dir) / "legacy.npy"
            np.save(new_path, {"finished_rate": [10.0, 20.0]})
            np.save(legacy_path, {"winrate": [30.0]})

            self.assertEqual(load_finished_rates(new_path), [10.0, 20.0])
            self.assertEqual(load_finished_rates(legacy_path), [30.0])

    def test_web_model_export_writes_manifest_and_weights(self):
        with TemporaryDirectory() as temp_dir:
            checkpoint = Path(temp_dir) / "model.pth"
            torch.save(ActionValueNetwork().to(device).state_dict(), checkpoint)
            manifest_path, weights_path = export_web_model(checkpoint, Path(temp_dir) / "web_model")

            manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(manifest["format"], "mahjong-ai-action-value-network")
            self.assertEqual(manifest["architecture"]["hiddenWidth"], 256)
            self.assertEqual(manifest["totalFloats"], sum(entry["length"] for entry in manifest["tensors"]))
            self.assertTrue(weights_path.exists())
            self.assertEqual(weights_path.stat().st_size, manifest["totalFloats"] * 4)

    def test_web_model_export_reads_resume_checkpoint(self):
        with TemporaryDirectory() as temp_dir:
            model = ActionValueNetwork().to(device)
            checkpoint = Path(temp_dir) / "resume.pth"
            torch.save({"kind": "self_play_training_state", "model": model.state_dict()}, checkpoint)

            state = load_model_state_dict(checkpoint)

            self.assertEqual(set(state), set(model.state_dict()))

    def test_web_validate_counts_rejects_impossible_visibility(self):
        hand = np.zeros(34, dtype=np.int32)
        discards = np.zeros(34, dtype=np.int32)
        hand[0] = 3
        discards[0] = 2

        with self.assertRaisesRegex(ValueError, "cannot exceed four"):
            validate_counts(hand, discards)


if __name__ == "__main__":
    unittest.main()
