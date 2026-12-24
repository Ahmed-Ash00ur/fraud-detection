#!lua
-- Return everything known before a payment, then record the payment, as one atomic step.
--
-- The answers match InMemoryBackend. Every payment window is [now - span, now), where `now` is the
-- payment's own time. The cost grows with the payments of one account in 24 hours.

local DAY, HOUR, MINUTE = 86400000, 3600000, 60000
local LATE = 10 * MINUTE -- how much older than the newest payment one may be and see a full day
local EWMA_TAU = 30 * DAY

local ready, seen, payer, sent, payer_inflow, payee_inflow, senders, payer_cashouts,
  payee_cashouts, device_accounts, subnet_accounts, price, frozen = unpack(KEYS)
local now_text, amount_text, spent_text, log_text, transaction, payer_id, payee_id, device, subnet,
  lat, lon, channel, fingerprint, remember = unpack(ARGV)
local now = tonumber(now_text)

if remember ~= '0' then -- '0' is used while loading history
  if redis.call('EXISTS', ready) == 0 then
    return redis.error_reply('NOTREADY the state has not been loaded')
  end
  local saved = redis.call('GET', seen)
  if saved then
    local first, answer = string.match(saved, '^(%S+) (.*)$')
    if first ~= fingerprint then
      return redis.error_reply('CONFLICT this transaction id was used for another payment')
    end
    return answer
  end
end

local function payments(key, span)
  return redis.call('ZRANGEBYSCORE', key, now - span, '(' .. now_text, 'WITHSCORES')
end

local function amount_of(member)
  return tonumber(string.match(member, ':(%d+)$'))
end

local function total(key, span)
  local rows, sum = payments(key, span), 0
  for i = 1, #rows, 2 do sum = sum + amount_of(rows[i]) end
  return sum
end

local function distinct(key, span)
  return redis.call('ZCOUNT', key, now - span, '(' .. now_text)
end

local function int(value)
  return string.format('%.0f', value)
end

-- A first sighting that is later than this payment had not happened yet.
local function first_seen(value)
  if value and tonumber(value) <= now then return value end
  return '-'
end

local function is_frozen(entity)
  return redis.call('SISMEMBER', frozen, entity) == 1
end

-- 1. Read.
local n1, n5, n60, n24, s5, s60, s24 = 0, 0, 0, 0, 0, 0, 0
local rows = payments(sent, DAY)
for i = 1, #rows, 2 do
  local age, amount = now - tonumber(rows[i + 1]), amount_of(rows[i])
  n24, s24 = n24 + 1, s24 + amount
  if age <= HOUR then n60, s60 = n60 + 1, s60 + amount end
  if age <= 5 * MINUTE then n5, s5 = n5 + 1, s5 + amount end
  if age <= MINUTE then n1 = n1 + 1 end
end

local in60, in24, insum = 0, 0, 0
rows = payments(payee_inflow, DAY)
for i = 1, #rows, 2 do
  in24, insum = in24 + 1, insum + amount_of(rows[i])
  if now - tonumber(rows[i + 1]) <= HOUR then in60 = in60 + 1 end
end

local device_field, payee_field = 'd:' .. device, 'p:' .. payee_id
local p = redis.call('HMGET', payer, 'last', 'lat', 'lon', 'w', 'total', 'log', 'log2', 'at',
  'devices', device_field, payee_field)
local last = p[1] and math.min(tonumber(p[1]), now)

-- What an analyst froze (stream/feedback.py keeps the set up to date).
local held = '-'
if is_frozen('account:' .. payer_id) then held = 'payer'
elseif is_frozen('account:' .. payee_id) then held = 'payee'
elseif device ~= '' and is_frozen('device:' .. device) then held = 'device' end

local answer = table.concat({
  int(n1), int(n5), int(n60), int(n24), int(s5), int(s60), int(s24),
  p[4] or '0', p[5] or '0', p[6] or '0', p[7] or '0',
  last and int(last) or '-', p[2] or '0', p[3] or '0',
  int(total(payer_inflow, 30 * MINUTE)),
  p[9] or '0', device ~= '' and first_seen(p[10]) or '-',
  device ~= '' and int(distinct(device_accounts, DAY)) or '0',
  subnet ~= '' and int(distinct(subnet_accounts, DAY)) or '0',
  first_seen(p[11]),
  int(in60), int(in24), int(insum),
  int(distinct(senders, HOUR)), int(distinct(senders, DAY)),
  int(total(payee_cashouts, DAY)),
  -- These two are kept with the answer, so that a retry is decided alike.
  redis.call('GET', price) or '-', held,
}, ' ')

-- 2. Record.
local function append(key)
  redis.call('ZADD', key, now_text, transaction .. ':' .. amount_text)
  redis.call('ZREMRANGEBYSCORE', key, '-inf', '(' .. int(now - DAY - LATE))
end

local function sighting(key, member)
  redis.call('ZADD', key, 'GT', now_text, member)
  redis.call('ZREMRANGEBYSCORE', key, '-inf', '(' .. int(now - DAY - LATE))
end

if channel ~= 'WALLET_CASH_IN' then -- a top-up is not spending
  append(sent)
  append(payee_inflow)
  sighting(senders, payer_id)
  local spent, log = tonumber(spent_text), tonumber(log_text)
  local w, at = tonumber(p[4] or '0'), tonumber(p[8] or now_text)
  local old, new = 1, 1 -- weights of what is stored and of this payment
  if now >= at then old = math.exp((at - now) / EWMA_TAU) else new = math.exp((now - at) / EWMA_TAU) end
  redis.call('HSET', payer,
    'w', string.format('%.17g', w * old + new),
    'total', string.format('%.17g', tonumber(p[5] or '0') * old + new * spent),
    'log', string.format('%.17g', tonumber(p[6] or '0') * old + new * log),
    'log2', string.format('%.17g', tonumber(p[7] or '0') * old + new * (log * log)),
    'at', int(math.max(at, now)))
end
if channel == 'WALLET_CASH_OUT' then append(payer_cashouts) end

if not p[1] or now >= tonumber(p[1]) then
  redis.call('HSET', payer, 'last', now_text, 'lat', lat, 'lon', lon)
end
if not p[11] or tonumber(p[11]) > now then redis.call('HSET', payer, payee_field, now_text) end
if device ~= '' then
  if not p[10] then redis.call('HINCRBY', payer, 'devices', 1) end
  if not p[10] or tonumber(p[10]) > now then redis.call('HSET', payer, device_field, now_text) end
  sighting(device_accounts, payer_id)
end
if subnet ~= '' then sighting(subnet_accounts, payer_id) end

if remember ~= '0' then
  redis.call('SET', seen, fingerprint .. ' ' .. answer, 'EX', remember)
end
return answer
