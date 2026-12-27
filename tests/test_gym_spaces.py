# Copyright (c) Meta Platforms, Inc. and affiliates.
#
# This source code is licensed under the CC BY-NC 4.0 license found in the
# LICENSE file in the root directory of this source tree.

import json
import unittest

from gymnasium import spaces

from metamotivo.envs.utils.gym_spaces import json_to_space, space_to_json


class TestGymSpaces(unittest.TestCase):
    def test_discrete_json_round_trip(self):
        for space in (spaces.Discrete(4), spaces.Discrete(5, start=-2), spaces.Dict({"mode": spaces.Discrete(3)})):
            with self.subTest(space=space):
                encoded = json.dumps(space_to_json(space))
                self.assertEqual(json_to_space(json.loads(encoded)), space)
