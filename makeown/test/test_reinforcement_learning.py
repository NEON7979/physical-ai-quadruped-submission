import numpy as np

# 環境の設定
num_states = 5
num_actions = 2
goal = 4

# 学習パラメータ
learning_rate = 0.1
gamma = 0.9
epsilon = 0.2
num_episodes = 200

# Qテーブルの初期化
q_table = np.zeros((num_states, num_actions))

# 強化学習
for episode in range(num_episodes):

    state = 0
    total_reward = 0.0

    for step in range(100):

        # 行動の選択
        if np.random.random() < epsilon:
            action = np.random.randint(num_actions)
        else:
            action = np.argmax(q_table[state])

        # 環境内で移動
        if action == 0:
            next_state = max(0, state - 1)
        else:
            next_state = min(goal, state + 1)

        # 報酬の計算
        done = next_state == goal

        if done:
            reward = 1.0
        else:
            reward = -0.1

        # Q値の更新
        if done:
            target = reward
        else:
            target = reward + gamma * np.max(q_table[next_state])

        q_table[state, action] += learning_rate * (
            target - q_table[state, action]
        )

        # 状態の更新
        state = next_state
        total_reward += reward

        # ゴールに到達したら終了
        if done:
            break

    if (episode + 1) % 20 == 0:
        print(
            f"Episode: {episode + 1}, "
            f"Reward: {total_reward:.2f}, "
            f"Steps: {step + 1}"
        )

# 学習結果
print("\n===== Q Table =====")
print(q_table)

# 学習後の動作確認
print("\n===== Test =====")

state = 0
print(f"Start: {state}")

for step in range(10):

    action = np.argmax(q_table[state])

    if action == 0:
        state = max(0, state - 1)
    else:
        state = min(goal, state + 1)

    print(f"Step: {step + 1}, Position: {state}")

    if state == goal:
        print("Goal!")
        break
