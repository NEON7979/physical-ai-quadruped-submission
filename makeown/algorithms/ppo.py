import torch


class PPO:

    def __init__(
        self,
        actor_critic,
        clip_param=0.2,
        value_loss_coef=0.5,
        entropy_coef=0.01,
        learning_rate=3e-4,
        max_grad_norm=1.0,
    ):

        # Actor-Criticネットワーク
        self.actor_critic = actor_critic

        # PPOの設定
        self.clip_param = clip_param
        self.value_loss_coef = value_loss_coef
        self.entropy_coef = entropy_coef

        # 学習に関する設定
        self.learning_rate = learning_rate
        self.max_grad_norm = max_grad_norm

        # Optimizerの生成
        self.optimizer = torch.optim.Adam(
            self.actor_critic.parameters(),
            lr=self.learning_rate,
        )


    # PPOの損失関数を計算する
    def compute_loss(
        self,
        observations,
        actions,
        old_log_probs,
        advantages,
        returns,
    ):

        # 現在の方策による行動の再評価
        new_log_probs, entropy, values = (
            self.actor_critic.evaluate_actions(
                observations,
                actions,
            )
        )

        # 方策の確率比
        ratio = torch.exp(
            new_log_probs - old_log_probs
        )

        # 通常のSurrogate Objective
        surrogate1 = ratio * advantages

        # クリッピングされたSurrogate Objective
        surrogate2 = torch.clamp(
            ratio,
            1.0 - self.clip_param,
            1.0 + self.clip_param,
        ) * advantages

        # Policy Loss
        policy_loss = -torch.min(
            surrogate1,
            surrogate2,
        ).mean()

        # Value Loss
        value_loss = (
            values - returns
        ).pow(2).mean()

        # Entropy
        entropy_bonus = entropy.mean()

        # Total Loss
        total_loss = (
            policy_loss
            + self.value_loss_coef * value_loss
            - self.entropy_coef * entropy_bonus
        )

        # 確率比がクリッピング範囲を超えた割合
        clip_fraction = (
            (ratio - 1.0).abs()
            > self.clip_param
        ).float().mean()

        # 各計算結果をまとめる
        loss_info = {
            "total_loss": total_loss.detach(),
            "policy_loss": policy_loss.detach(),
            "value_loss": value_loss.detach(),
            "entropy": entropy_bonus.detach(),
            "ratio_mean": ratio.mean().detach(),
            "ratio_min": ratio.min().detach(),
            "ratio_max": ratio.max().detach(),
            "clip_fraction": clip_fraction.detach(),
        }

        return total_loss, loss_info

        # ネットワークのパラメータを更新する
    def update(
        self,
        observations,
        actions,
        old_log_probs,
        advantages,
        returns,
    ):

        # 損失関数の計算
        total_loss, loss_info = self.compute_loss(
            observations=observations,
            actions=actions,
            old_log_probs=old_log_probs,
            advantages=advantages,
            returns=returns,
        )

        # 前回の勾配を初期化
        self.optimizer.zero_grad()

        # 逆伝播による勾配の計算
        total_loss.backward()

        # 勾配クリッピング
        grad_norm = torch.nn.utils.clip_grad_norm_(
            self.actor_critic.parameters(),
            max_norm=self.max_grad_norm,
            error_if_nonfinite=True,
        )

        # パラメータの更新
        self.optimizer.step()

        # クリッピング前の勾配ノルムを保存
        loss_info["grad_norm"] = grad_norm.detach()

        return loss_info


        # Rollout Bufferを使用した複数回の学習
    def update_from_buffer(
        self,
        buffer,
        num_mini_batches=4,
        num_epochs=5,
    ):

        # 学習結果の集計
        total_info = {}
        num_updates = 0

        # ミニバッチごとにパラメータを更新
        for batch in buffer.mini_batch_generator(
            num_mini_batches=num_mini_batches,
            num_epochs=num_epochs,
        ):

            # 1回分のパラメータ更新
            update_info = self.update(
                **batch
            )

            # 学習結果を加算
            for name, value in update_info.items():

                if name not in total_info:
                    total_info[name] = value.clone()

                else:
                    total_info[name] += value

            num_updates += 1

        # 学習結果の平均を計算
        mean_info = {
            name: value / num_updates
            for name, value in total_info.items()
        }

        # 更新回数を保存
        mean_info["num_updates"] = num_updates

        return mean_info