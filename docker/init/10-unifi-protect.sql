-- SPDX-License-Identifier: AGPL-3.0-or-later
-- Runs once, on the first start of an empty database volume.
-- The role and database Protect expects on an AI Key (docs/linux.md): Protect connects as
-- "unifi-protect" with the real device's default password, rotates it later
-- (changeUserPassword, which diy-key applies over the shared socket), and runs its own schema
-- migration. That migration creates extensions (vector, pg_trgm, intarray), so the role must be
-- a superuser (confirmed live).
CREATE ROLE "unifi-protect" WITH LOGIN SUPERUSER PASSWORD 'unifi-protect';
CREATE DATABASE "unifi-protect" OWNER "unifi-protect";
