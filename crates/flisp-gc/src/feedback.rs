use crate::nursery::AllocationWindow;
use crate::object::{HeapRef, header_forwarded_addr, header_is_forwarded};
use std::ops::Range;

pub(crate) const PERIOD: u8 = 64;
const MAX_PROBES: usize = 16;
const MIN_PROBES: u8 = 8;
const REQUIRED_COHORTS: u8 = 2;
const IDLE_LIMIT: u8 = 8;
const BACKOFF: u8 = 4;

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(crate) enum Placement {
    Young,
    Sample,
    Mature,
}

#[derive(Default)]
pub(crate) struct Feedback {
    slots: Vec<u16>,
    sites: Vec<Site>,
    seed: u32,
    minors_since_major: u8,
    had_major: bool,
    backoff: u8,
}

#[derive(Default)]
struct Site {
    key: u32,
    streak: u8,
    idle: u8,
    until_probe: u8,
    cohort: Cohort,
    probes: Vec<HeapRef>,
}

#[derive(Default)]
struct Cohort {
    seen: u32,
    initial: u8,
    promoted: u8,
}

fn draw(seed: &mut u32) -> u32 {
    *seed = seed.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
    *seed
}

impl Feedback {
    pub(crate) fn decide(&mut self, site: u32, window: &mut AllocationWindow) -> Placement {
        let slots = window.countdown.len();
        let index = site as u8 as usize;
        let countdown = &mut window.countdown[index];
        if *countdown > 1 {
            *countdown -= 1;
            return Placement::Young;
        }
        if self.backoff != 0 {
            *countdown = PERIOD;
            return Placement::Young;
        }
        if self.slots.is_empty() {
            self.slots.resize(slots, u16::MAX);
        }
        let slot = &mut self.slots[index];
        if *slot == u16::MAX {
            *slot = self.sites.len() as u16;
            self.sites.push(Site::default());
        }
        let entry = &mut self.sites[*slot as usize];
        if entry.key != site {
            entry.reset(site);
        }
        if entry.streak >= REQUIRED_COHORTS {
            *countdown = 1;
            entry.until_probe -= 1;
            if entry.until_probe != 0 {
                return Placement::Mature;
            }
            entry.until_probe = PERIOD;
        } else {
            *countdown = PERIOD - 8 + (draw(&mut self.seed) >> 28) as u8;
        }
        if entry.cohort.initial == 0 {
            Placement::Sample
        } else {
            Placement::Young
        }
    }

    pub(crate) fn is_mature(&self, site: u32) -> bool {
        let entry = &self.sites[self.slots[site as u8 as usize] as usize];
        entry.key == site && entry.streak >= REQUIRED_COHORTS
    }

    pub(crate) fn sample(&mut self, site: u32, obj: HeapRef) {
        let entry = &mut self.sites[self.slots[site as u8 as usize] as usize];
        if entry.key != site || entry.cohort.initial != 0 {
            return;
        }
        entry.cohort.seen = entry.cohort.seen.saturating_add(1);
        if entry.probes.len() < MAX_PROBES {
            if entry.probes.capacity() == 0 {
                entry.probes.reserve_exact(MAX_PROBES);
            }
            entry.probes.push(obj);
        } else {
            let slot = (u64::from(draw(&mut self.seed)) * u64::from(entry.cohort.seen)) >> 32;
            if let Some(probe) = entry.probes.get_mut(slot as usize) {
                *probe = obj;
            }
        }
    }

    pub(crate) fn observe(&mut self, window: &mut AllocationWindow, base: usize, to: Range<usize>) {
        self.minors_since_major = self.minors_since_major.saturating_add(1);
        if self.backoff != 0 {
            self.backoff -= 1;
            return;
        }
        let from = base..window.cursor;
        for site in &mut self.sites {
            let countdown = &mut window.countdown[site.key as u8 as usize];
            if !site.probes.is_empty() {
                site.observe(countdown, &from, &to);
            } else if site.streak != 0 {
                site.idle += 1;
                if site.idle == IDLE_LIMIT {
                    site.reset(0);
                    *countdown = PERIOD;
                }
            }
        }
    }

    pub(crate) fn sweep_unmarked(&mut self, window: &mut AllocationWindow, base: usize, live: impl Fn(HeapRef) -> bool) {
        for site in &mut self.sites {
            if site.probes.is_empty() {
                continue;
            }
            site.probes.retain(|probe| {
                assert!((base..window.cursor).contains(&probe.0));
                live(*probe)
            });
            if site.probes.is_empty() {
                site.finish(&mut window.countdown[site.key as u8 as usize]);
            }
        }
    }

    pub(crate) fn major(&mut self, window: &mut AllocationWindow, reclaimed: usize, before: usize) {
        let frequent = self.had_major && self.minors_since_major < 3;
        self.had_major = true;
        self.minors_since_major = 0;
        if before != 0 && (frequent || reclaimed > before / 2) {
            self.backoff = BACKOFF;
            for site in &mut self.sites {
                site.reset(0);
            }
            window.countdown.fill(PERIOD);
        }
    }
}

impl Site {
    fn reset(&mut self, key: u32) {
        self.probes.clear();
        *self = Self {
            key,
            probes: std::mem::take(&mut self.probes),
            ..Self::default()
        };
    }

    fn observe(&mut self, countdown: &mut u8, from: &Range<usize>, to: &Range<usize>) {
        self.idle = 0;
        if self.cohort.initial == 0 {
            self.cohort.initial = self.probes.len() as u8;
        }
        self.probes.retain_mut(|probe| {
            assert!(from.contains(&probe.0));
            let header = unsafe { probe.read_header() };
            if !header_is_forwarded(header) {
                return false;
            }
            *probe = header_forwarded_addr(header);
            if to.contains(&probe.0) {
                return true;
            }
            self.cohort.promoted += 1;
            false
        });
        if self.probes.is_empty() {
            self.finish(countdown);
        }
    }

    fn finish(&mut self, countdown: &mut u8) {
        let cohort = std::mem::take(&mut self.cohort);
        if cohort.initial >= MIN_PROBES && cohort.promoted * 4 >= cohort.initial * 3 {
            if self.streak < REQUIRED_COHORTS {
                self.streak += 1;
                if self.streak == REQUIRED_COHORTS {
                    self.until_probe = PERIOD;
                    *countdown = 1;
                }
            }
        } else {
            if self.streak >= REQUIRED_COHORTS {
                *countdown = PERIOD;
            }
            self.streak = 0;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::heap::{Heap, HeapConfig, SimpleRoots};
    use crate::nursery::Nursery;
    use crate::object::{BuiltInDescs, SpaceKind, header_space};
    use flisp_common::OriginId;

    const SITE: u32 = 11;
    const BATCH: usize = 2048;

    fn heap() -> Heap {
        Heap::new(HeapConfig {
            nursery_bytes: 128 * 1024,
            tenure_age: 1,
            poison_freed: true,
            ..HeapConfig::default()
        })
    }

    fn allocate(heap: &mut Heap, site: u32) -> HeapRef {
        heap.alloc_native_words(
            BuiltInDescs::NATIVE_RECORD,
            &[],
            &mut [42],
            &[0],
            OriginId::DUMMY,
            site,
            &mut SimpleRoots::default(),
        )
    }

    fn placement(heap: &mut Heap, site: u32) -> SpaceKind {
        header_space(unsafe { allocate(heap, site).read_header() })
    }

    fn cohort(heap: &mut Heap, retained: usize) {
        let mut objects = [HeapRef::NULL; BATCH];
        for object in &mut objects {
            *object = allocate(heap, SITE);
        }
        let mut roots = SimpleRoots {
            refs: objects.iter_mut().collect(),
            anys: vec![],
        };
        heap.collect_minor(&mut roots);
        roots.refs.truncate(retained);
        heap.collect_minor(&mut roots);
    }

    #[test]
    fn follows_young_copies_and_requires_repeated_promotion() {
        let mut heap = heap();
        for retained in [BATCH, 0, BATCH] {
            cohort(&mut heap, retained);
            assert_eq!(placement(&mut heap, SITE), SpaceKind::Nursery);
        }
        cohort(&mut heap, BATCH);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Immix);
        cohort(&mut heap, 0);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Nursery);
    }

    #[test]
    fn colliding_site_does_not_inherit_placement_or_previous_cohorts() {
        let mut heap = heap();
        cohort(&mut heap, BATCH);
        cohort(&mut heap, BATCH);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Immix);
        assert_eq!(placement(&mut heap, SITE + 256), SpaceKind::Nursery);
        cohort(&mut heap, BATCH);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Nursery);
    }

    #[test]
    fn cold_helpers_share_the_native_sampling_clock() {
        let mut feedback = Feedback::default();
        let window = &mut Nursery::new(4096).window;
        let mut samples = 0;
        for i in 0..8192 {
            if i % 2 == 0 {
                let countdown = &mut window.countdown[SITE as usize];
                *countdown -= 1;
                if *countdown != 0 {
                    continue;
                }
            }
            samples += usize::from(feedback.decide(SITE, window) == Placement::Sample);
        }
        assert!((110..150).contains(&samples));
    }

    #[test]
    fn major_churn_stops_pretenuring_until_fresh_evidence() {
        let mut heap = heap();
        cohort(&mut heap, BATCH);
        cohort(&mut heap, BATCH);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Immix);
        heap.collect_major(&mut SimpleRoots::default());
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Nursery);
        for _ in 0..BACKOFF {
            heap.collect_minor(&mut SimpleRoots::default());
        }
        cohort(&mut heap, BATCH);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Nursery);
        cohort(&mut heap, BATCH);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Immix);
    }

    #[test]
    fn major_during_allocation_revokes_stale_pretenuring() {
        let mut heap = Heap::new(HeapConfig {
            nursery_bytes: 128 * 1024,
            tenure_age: 1,
            major_gc_threshold_bytes: BATCH * 2 * 16 + 16,
            poison_freed: true,
            ..HeapConfig::default()
        });
        cohort(&mut heap, BATCH);
        cohort(&mut heap, BATCH);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Immix);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Nursery);
        assert_eq!(heap.stats.major_collections, 1);
        assert_eq!(heap.stats.pretenured_bytes, 16);
    }

    #[test]
    fn feedback_does_not_keep_unmarked_young_probes_after_a_major() {
        let mut heap = heap();
        let owner = heap.alloc_var(BuiltInDescs::BUF_REF, BATCH, OriginId::DUMMY, &mut SimpleRoots::default());
        let mut live = heap.alloc_var(BuiltInDescs::BUF_U8, BATCH * 16, OriginId::DUMMY, &mut SimpleRoots::default());
        for i in 0..BATCH {
            let obj = allocate(&mut heap, SITE);
            unsafe { owner.var_data_ptr().cast::<HeapRef>().add(i).write(obj) };
        }
        heap.collect_major(&mut SimpleRoots { refs: vec![&mut live], anys: vec![] });
        assert_eq!(heap.stats.current_live_bytes, heap.nursery_used() + BATCH * 16 + 16);
        assert!(heap.nursery_used() > 0);
        heap.collect_minor(&mut SimpleRoots { refs: vec![&mut live], anys: vec![] });
        assert_eq!(heap.nursery_used(), 0);
        cohort(&mut heap, BATCH);
        assert_eq!(placement(&mut heap, SITE), SpaceKind::Nursery);
    }

    #[test]
    fn frequent_majors_suspend_sampling_even_with_no_garbage() {
        let mut feedback = Feedback::default();
        let window = &mut Nursery::new(4096).window;
        feedback.major(window, 0, 1024);
        assert!((0..128).any(|_| feedback.decide(SITE, window) == Placement::Sample));
        let base = window.cursor;
        feedback.observe(window, base, 0..0);
        feedback.major(window, 0, 2048);
        for _ in 0..128 {
            assert_eq!(feedback.decide(SITE, window), Placement::Young);
        }
    }
}
