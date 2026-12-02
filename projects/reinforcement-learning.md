# Обучение агентов с подкреплением

[Расширенный ноутбук](../notebooks/classical-ml/rl_policy_benchmark.ipynb) · [PDF-разбор](../reports/reinforcement-learning.pdf)

Четыре эксперимента охватывают табличные марковские процессы, DQN для кадров игры и методы обучения политики для непрерывных действий.

| Эксперимент | Что есть в коде |
| --- | --- |
| [Value Iteration и Policy Iteration](../notebooks/archive/reinforcement-learning/HW1/hw-1-value-policy-iteration-ishakova.ipynb) | Расчёт значения действия из переходов MDP, поиск и проверка политики на FrozenLake. |
| [DQN](../notebooks/archive/reinforcement-learning/HW2/hw_2_dqn_cnn_ishakova.ipynb) | Предобработка кадров Atari Breakout, свёрточная Q-сеть, replay buffer и target network. |
| [PPO](../notebooks/archive/reinforcement-learning/HW3/ppo_ishakova.ipynb) | Сбор траекторий, оценка преимущества GAE и ограничение изменения политики при обновлении. |
| [SAC](../notebooks/archive/reinforcement-learning/HW4/sac_ishakova.ipynb) | Гауссовская политика с ограничением действий, два критика и целевые сети для Ant. |

Сохранённая оценка SAC — **1295,1 средней суммарной награды за 20 эпизодов** в Ant при лимите 1000 шагов на эпизод. Контрольный уровень в проверке курса — 1000. Число относится к одному обученному агенту в сохранённом запуске. Для доступной локальной проверки табличных алгоритмов есть [отдельный пример Gridworld](../notebooks/classical-ml/gridworld_dynamic_programming.ipynb).
