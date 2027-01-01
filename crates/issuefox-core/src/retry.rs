use std::time::Duration;

use jiff::Timestamp;
use jiff::fmt::rfc2822::DateTimeParser;
use reqwest::header::{HeaderMap, RETRY_AFTER};

pub(crate) fn parse_retry_after(headers: &HeaderMap, now: Timestamp) -> Option<Duration> {
    let trimmed = headers.get(RETRY_AFTER)?.to_str().ok()?.trim();
    if let Ok(secs) = trimmed.parse::<u64>() {
        return Some(Duration::from_secs(secs));
    }
    let dt = DateTimeParser::new().parse_timestamp(trimmed).ok()?;
    let secs = dt.duration_since(now).as_secs().max(0) as u64;
    Some(Duration::from_secs(secs))
}

pub(crate) fn retry_delay(
    headers: &HeaderMap,
    attempt: u32,
    base_delay: Duration,
    max_backoff: Duration,
    max_retry_after: Duration,
) -> Duration {
    if let Some(delay) = parse_retry_after(headers, Timestamp::now()) {
        return delay.min(max_retry_after);
    }

    let multiplier = 1u32.checked_shl(attempt).unwrap_or(u32::MAX);
    base_delay.saturating_mul(multiplier).min(max_backoff)
}

#[cfg(test)]
mod tests {
    use jiff::SignedDuration;
    use jiff::fmt::rfc2822::DateTimePrinter;

    use super::*;

    fn headers_with_retry_after(value: &str) -> HeaderMap {
        let mut headers = HeaderMap::new();
        headers.insert(RETRY_AFTER, value.parse().unwrap());
        headers
    }

    #[test]
    fn parse_retry_after_handles_seconds_http_dates_and_invalid_values() {
        let now: Timestamp = "2026-01-01T12:00:00Z".parse().unwrap();

        assert_eq!(parse_retry_after(&HeaderMap::new(), now), None);
        assert_eq!(
            parse_retry_after(&headers_with_retry_after("0"), now),
            Some(Duration::from_secs(0))
        );
        assert_eq!(
            parse_retry_after(&headers_with_retry_after(" 45 "), now),
            Some(Duration::from_secs(45))
        );

        let future_gmt = (now + SignedDuration::from_secs(90))
            .strftime("%a, %d %b %Y %H:%M:%S GMT")
            .to_string();
        assert_eq!(
            parse_retry_after(&headers_with_retry_after(&future_gmt), now),
            Some(Duration::from_secs(90))
        );

        let past_rfc2822 = DateTimePrinter::new()
            .timestamp_to_string(&(now - SignedDuration::from_secs(30)))
            .unwrap();
        assert_eq!(
            parse_retry_after(&headers_with_retry_after(&past_rfc2822), now),
            Some(Duration::from_secs(0))
        );

        assert_eq!(
            parse_retry_after(&headers_with_retry_after("-5"), now),
            None
        );
        assert_eq!(
            parse_retry_after(&headers_with_retry_after("not-a-date"), now),
            None
        );
    }

    #[test]
    fn retry_delay_separates_backoff_and_retry_after_caps() {
        let base = Duration::from_secs(1);
        let max_backoff = Duration::from_secs(10);
        let max_retry_after = Duration::from_secs(120);

        let empty = HeaderMap::new();
        assert_eq!(
            retry_delay(&empty, 0, base, max_backoff, max_retry_after),
            Duration::from_secs(1)
        );
        assert_eq!(
            retry_delay(&empty, 3, base, max_backoff, max_retry_after),
            Duration::from_secs(8)
        );
        assert_eq!(
            retry_delay(&empty, 4, base, max_backoff, max_retry_after),
            max_backoff
        );
        assert_eq!(
            retry_delay(&empty, u32::MAX, base, max_backoff, max_retry_after),
            max_backoff
        );

        assert_eq!(
            retry_delay(
                &headers_with_retry_after("45"),
                0,
                base,
                max_backoff,
                max_retry_after,
            ),
            Duration::from_secs(45)
        );
        assert_eq!(
            retry_delay(
                &headers_with_retry_after("300"),
                0,
                base,
                max_backoff,
                max_retry_after,
            ),
            max_retry_after
        );
        assert_eq!(
            retry_delay(
                &headers_with_retry_after("invalid"),
                2,
                base,
                max_backoff,
                max_retry_after,
            ),
            Duration::from_secs(4)
        );
    }
}
