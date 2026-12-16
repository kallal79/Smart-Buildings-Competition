# Smart Buildings: heat-balance dispatch with soak-aware start and holiday release

Built on nmindui's `HeatBalanceDispatchPolicy`
(https://www.kaggle.com/code/nmindui/smartbuildingbynmindui): the zone heat-balance observer,
the per-air-handler operating-point search and the thermal occupancy sensing are unchanged.
The policy source below is that controller plus optional switches (all off by default, so it
reproduces the original exactly); the last cell turns on the ones listed here.

Changes switched on:

- **Holiday release** (`EMPTY_ADAPTIVE`): a weekday on which nobody has arrived is given up
  once the empty building is improbable for a working day (each occupant arrives with
  probability 1/36 per step from 06:00), instead of after a fixed hour.
- **Soak-aware start** (`SOAK_LEAD`): a pre-heat that follows more than 16 idle hours (a weekend,
  or the night after a holiday) uses its own self-tuned lead and a 5-hour cap, so Mondays and
  post-holiday mornings start early enough while ordinary mornings keep their short lead.
- **Leaner comfort margin** (`BASE_MARGIN` 0.03 K).
- **Night pre-cooling with outside air** (`NIGHT_COOL`): before a cooling-dominated day, cool
  night air (fans only, no chiller) brings the zones down to 1 K above the lower comfort limit.

Only the supplied metadata and current or past observations are used.
