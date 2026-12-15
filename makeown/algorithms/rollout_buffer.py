import torch


class RolloutBuffer:

    def __init__(
        self,
        num_steps,
        num_envs,
        num_obs,
        num_actions,
        device="cuda:0",
    ):

        # 基本設定
        self.num_steps = num_steps
        self.num_envs = num_envs
        self.num_obs = num_obs
        self.num_actions = num_actions
        self.device = torch.device(device)

        # 現在の保存位置
        self.step = 0

        # 観測情報
        self.observations = torch.zeros(
            (num_steps, num_envs, num_obs),
            device=self.device,
        )

        # 行動
        self.actions = torch.zeros(
            (num_steps, num_envs, num_actions),
            device=self.device,
        )

        # 報酬
        self.rewards = torch.zeros(
            (num_steps, num_envs),
            device=self.device,
        )

        # 終了判定
        self.dones = torch.zeros(
            (num_steps, num_envs),
            dtype=torch.bool,
            device=self.device,
        )

        # 状態価値
        self.values = torch.zeros(
            (num_steps, num_envs),
            device=self.device,
        )

        # 行動の対数確率
        self.log_probs = torch.zeros(
            (num_steps, num_envs),
            device=self.device,
        )

        # 次の状態価値
        self.next_values = torch.zeros(
            (num_steps, num_envs),
            device=self.device,
        )

        # 転倒などによる終了
        self.terminated = torch.zeros(
            (num_steps, num_envs),
            dtype=torch.bool,
            device=self.device,
        )

        # 時間制限による終了
        self.time_outs = torch.zeros(
            (num_steps, num_envs),
            dtype=torch.bool,
            device=self.device,
        )

        # Advantageの保存領域
        self.advantages = torch.zeros(
            (num_steps, num_envs),
            device=self.device,
        )

        # Returnの保存領域
        self.returns = torch.zeros(
            (num_steps, num_envs),
            device=self.device,
        )

    # 1ステップ分の経験データを保存
    @torch.no_grad()
    def add(
        self,
        observations,
        actions,
        rewards,
        dones,
        values,
        log_probs,
        next_values,
        terminated,
        time_outs,
    ):

        # 保存領域がいっぱいの場合
        if self.step >= self.num_steps:
            raise RuntimeError("Rollout buffer is full.")

        # 現在のステップにデータを保存
        self.observations[self.step].copy_(observations)
        self.actions[self.step].copy_(actions)
        self.rewards[self.step].copy_(rewards)
        self.dones[self.step].copy_(dones)
        self.values[self.step].copy_(values)
        self.log_probs[self.step].copy_(log_probs)
        self.next_values[self.step].copy_(next_values)
        self.terminated[self.step].copy_(terminated)
        self.time_outs[self.step].copy_(time_outs)

        # 保存位置を進める
        self.step += 1


    # GAEによるAdvantageとReturnの計算
    @torch.no_grad()
    def compute_returns_and_advantages(
        self,
        gamma=0.99,
        gae_lambda=0.95,
    ):

        # すべての経験が保存されているか確認
        if not self.is_full():
            raise RuntimeError("Rollout buffer is not full.")

        # 次のステップのAdvantageを初期化
        gae = torch.zeros(
            self.num_envs,
            device=self.device,
        )

        # 最後のステップから逆順に計算
        for step in reversed(range(self.num_steps)):

            # 次の状態価値を考慮するか判定
            bootstrap_mask = (
                ~self.terminated[step]
            ).float()

            # 次のAdvantageを考慮するか判定
            continuation_mask = (
                ~self.dones[step]
            ).float()

            # TD誤差の計算
            delta = (
                self.rewards[step]
                + gamma
                * self.next_values[step]
                * bootstrap_mask
                - self.values[step]
            )

            # GAEの計算
            gae = (
                delta
                + gamma
                * gae_lambda
                * continuation_mask
                * gae
            )

            # Advantageを保存
            self.advantages[step].copy_(gae)

        # Returnの計算
        self.returns.copy_(
            self.advantages + self.values
        )


    # Advantageの正規化
    @torch.no_grad()
    def normalize_advantages(self):

        if not self.is_full():
            raise RuntimeError("Rollout buffer is not full.")

        # 平均と標準偏差を計算
        mean = self.advantages.mean()

        std = self.advantages.std(
            unbiased=False
        )

        # Advantageを正規化
        self.advantages.copy_(
            (self.advantages - mean)
            / (std + 1e-8)
        )

        # ミニバッチの生成
    def mini_batch_generator(
        self,
        num_mini_batches=4,
        num_epochs=5,
    ):

        # 経験データがすべて保存されているか確認
        if not self.is_full():
            raise RuntimeError("Rollout buffer is not full.")

        # 経験データの総数
        batch_size = self.num_steps * self.num_envs

        # ミニバッチ数とEpoch数の確認
        if num_mini_batches <= 0 or num_epochs <= 0:
            raise ValueError(
                "Batch count and epoch count must be positive."
            )

        if batch_size % num_mini_batches != 0:
            raise ValueError(
                "Batch size must be divisible by num_mini_batches."
            )

        # ミニバッチのサイズ
        mini_batch_size = batch_size // num_mini_batches

        # 経験データを学習用の形状に変換
        observations = self.observations.reshape(
            -1, self.num_obs
        )

        actions = self.actions.reshape(
            -1, self.num_actions
        )

        old_log_probs = self.log_probs.reshape(-1)
        advantages = self.advantages.reshape(-1)
        returns = self.returns.reshape(-1)

        # 複数Epochの学習
        for epoch in range(num_epochs):

            # 経験データのインデックスをランダムに並べ替える
            indices = torch.randperm(
                batch_size,
                device=self.device,
            )

            # ミニバッチごとに経験データを取り出す
            for start in range(
                0, batch_size, mini_batch_size
            ):

                end = start + mini_batch_size

                batch_indices = indices[start:end]

                yield {
                    "observations": observations[batch_indices],
                    "actions": actions[batch_indices],
                    "old_log_probs": old_log_probs[batch_indices],
                    "advantages": advantages[batch_indices],
                    "returns": returns[batch_indices],
                }

    # 保存領域がいっぱいか確認
    def is_full(self):

        return self.step == self.num_steps

    # 保存位置を初期化
    def clear(self):

        self.step = 0