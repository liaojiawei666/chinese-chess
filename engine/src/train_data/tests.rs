use super::*;
use bytes::Bytes;

#[test]
fn schedule_uses_only_live_progress_and_respects_credit() {
    let mut replay = TrainData::new(256, 256, 256, 2., 0., 4096, None).unwrap();
    replay.policy.mix = Mix {
        initial: 0.75,
        stable: 0.25,
        transition: 512,
    };
    replay.teacher.rows.resize(256, Bytes::new());
    replay.teacher.received = 256;
    assert_eq!(replay.ratio(), 0.75);
    assert_eq!(
        replay
            .policy
            .counts(&replay.live, &replay.teacher, replay.received()),
        (0, 256)
    );
    replay.live.rows.resize(256, Bytes::new());
    replay.live.received = 256;
    assert_eq!(
        replay
            .policy
            .counts(&replay.live, &replay.teacher, replay.received()),
        (128, 128)
    );
    replay.live.sampled = 500;
    assert_eq!(
        replay
            .policy
            .counts(&replay.live, &replay.teacher, replay.received()),
        (12, 244)
    );
    for n in [512, 1024] {
        replay.live.received = n;
        assert_eq!(
            replay
                .policy
                .counts(&replay.live, &replay.teacher, replay.received()),
            (192, 64)
        );
    }
}

#[test]
fn arena_positions_are_excluded_on_ingest_and_restore() {
    let create = || TrainData::new(8, 2, 2, 2., 0., 32, None).unwrap();
    let mut data = create();
    let mut frame = Vec::new();
    frame.put_u16_le(130);
    frame.extend_from_slice(&[0; 128]);
    for pool in [&mut data.live, &mut data.teacher] {
        pool.pending = frame.clone().into();
        pool.push(8, &data.excluded).unwrap();
        pool.pending = frame.clone().into();
    }
    let state = data.snapshot();
    let mut resumed = create();
    let mut key = vec![0; 91];
    key[90] = 255;
    resumed.exclude_positions(vec![key]).unwrap();
    resumed.restore(&state, false).unwrap();
    for pool in [&mut resumed.live, &mut resumed.teacher] {
        assert!(pool.rows.is_empty());
        pool.push(8, &resumed.excluded).unwrap();
        assert!(pool.rows.is_empty());
        assert_eq!(pool.received, 1);
    }
}

#[test]
fn fade_uses_total_received_and_stops_teacher_fallback() {
    let mut data = TrainData::new(256, 256, 256, 2., 0., 100_000_000, None).unwrap();
    data.policy.mix = Mix {
        initial: 1.,
        stable: 0.25,
        transition: 500_000,
    };
    data.first_pass = Some(10_000_000);
    data.teacher.received = 15_000_000;
    data.teacher.rows.resize(256, Bytes::new());
    data.live.rows.resize(256, Bytes::new());
    for (total, ratio, teacher) in [
        (30_000_000, 0.25, 64),
        (40_000_000, 0.125, 32),
        (50_000_000, 0., 0),
        (99_999_999, 0., 0),
    ] {
        data.live.received = total - 10_000_000;
        assert_eq!(data.ratio(), ratio);
        assert!(data.ready());
        assert_eq!(
            data.policy
                .counts(&data.live, &data.teacher, data.received()),
            (256 - teacher, teacher)
        );
    }
    data.live.sampled = data.live.received * 2;
    assert!(!data.ready());
    assert!(data.next_batch(|| Ok(None)).unwrap().is_none());
}
