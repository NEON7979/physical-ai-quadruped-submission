import torch
import torch.nn as nn
from torch.distributions import Normal

import math
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.distributions import Normal

class ActorCritic(nn.Module):

    def __init__(
            self, 
            num_obs=48,
            num_actions=12,
            init_std=0.5,
            policy_type="gaussian",
            ):

        super().__init__()

        # 観測と行動の次元数
        self.num_obs = num_obs
        self.num_actions = num_actions

        # 行動生成方式の確認
        if policy_type not in (
            "gaussian",
            "squashed_gaussian",
        ):
            raise ValueError(
                f"Unknown policy type: {policy_type}"
            )

        self.policy_type = policy_type

        # Actorネットワーク
        self.actor = nn.Sequential(
            nn.Linear(num_obs, 256),
            nn.ELU(),

            nn.Linear(256, 128),
            nn.ELU(),

            nn.Linear(128, 64),
            nn.ELU(),

            nn.Linear(64, num_actions),
        )

        # Criticネットワーク
        self.critic = nn.Sequential(
            nn.Linear(num_obs, 256),
            nn.ELU(),

            nn.Linear(256, 128),
            nn.ELU(),

            nn.Linear(128, 64),
            nn.ELU(),

            nn.Linear(64, 1),
        )

        # 行動分布の標準偏差を管理する学習パラメータ
        self.log_std = nn.Parameter(
            torch.full(
                (num_actions,),
                init_std,
            ).log()
        )

    # 観測情報から行動分布の平均を計算する
    def get_action_mean(self, observations):

        action_mean = self.actor(observations)

        return action_mean

    # 観測情報から状態価値を計算する
    def get_value(self, observations):

        values = self.critic(observations)

        return values.squeeze(-1)

    # 行動分布の平均と状態価値をまとめて計算する
    def forward(self, observations):

        action_mean = self.get_action_mean(observations)

        values = self.get_value(observations)

        return action_mean, values

    # 観測情報から行動の確率分布を生成する
    def get_distribution(self, observations):

        mean = self.get_action_mean(observations)

        std = torch.exp(self.log_std)

        std = std.expand_as(mean)

        distribution = Normal(mean, std)

        return distribution

    # 正規分布から生成した行動を環境用の行動に変換する
    def transform_actions(self, raw_actions):

        if self.policy_type == "squashed_gaussian":

            return torch.tanh(raw_actions)

        return raw_actions


    # サンプリングを行わずに行動を生成する
    def get_deterministic_actions(self, observations):

        raw_actions = self.get_action_mean(
            observations
        )

        return self.transform_actions(raw_actions)


    # 行動の対数確率を計算する
    def compute_log_probs(self, distribution, raw_actions):

        log_probs = distribution.log_prob(raw_actions)

        if self.policy_type == "squashed_gaussian":

            # tanh変換によるヤコビアンの補正
            log_det_jacobian = 2.0 * (
                math.log(2.0)
                - raw_actions
                - F.softplus(-2.0 * raw_actions)
            )

            log_probs = log_probs - log_det_jacobian

        return log_probs.sum(dim=-1)

   # 確率分布から行動をサンプリングする
    def act(self, observations, return_raw_actions=False):

        distribution = self.get_distribution(
            observations
        )

        # tanh変換前の行動
        raw_actions = distribution.sample()

        # 環境に適用する行動
        actions = self.transform_actions(
            raw_actions
        )

        # 行動の対数確率
        log_probs = self.compute_log_probs(
            distribution,
            raw_actions,
        )

        # 状態価値
        values = self.get_value(observations)

        if return_raw_actions:

            return actions, raw_actions, log_probs, values

        return actions, log_probs, values

    # 過去に実行した行動を現在の方策で再評価する
    def evaluate_actions(self, observations, actions):

        distribution = self.get_distribution(
            observations
        )

        # Bufferから受け取るactionsはtanh変換前の行動
        log_probs = self.compute_log_probs(
            distribution,
            actions,
        )

        # エントロピーの計算
        if self.policy_type == "squashed_gaussian":

            entropy_samples = distribution.rsample()

            entropy = -self.compute_log_probs(
                distribution,
                entropy_samples,
            )

        else:

            entropy = distribution.entropy().sum(dim=-1)

        # 状態価値
        values = self.get_value(observations)

        return log_probs, entropy, values 