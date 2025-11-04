# 5–20M vs scripted to learn returns/positioning
python play.py train --opponent scripted --timesteps 20000000 --model ppo_pong_v2

# 20–80M self-play with reasonable chunk size (20k–100k)
python play.py train --opponent agent --timesteps 30000000 --chunk 50000 --model ppo_pong_v2